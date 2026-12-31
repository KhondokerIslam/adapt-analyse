"""Causal "turn off one layer" interventions used by causal_turnoff.py.

What "turning off layer i" means depends on the adaptation method:

  prompt       : bypass transformer block i entirely - its output is replaced
                 by its input (residual pass-through), so the block adds
                 nothing to the residual stream.            -> bypass_block()
  steer        : steer every block as usual EXCEPT block i, which gets no
                 steering vector.          -> MultiLayerActivationSteerer(skip_layers=...)
  lora         : the LoRA adapter (trained once, on all layers) is zeroed
                 on every module of block i at inference.   -> disable_lora_layer()

Layer indices are 0-based block indices (model.model.layers[i]). For the
persona-vector tensor that means block i <-> vectors[i + 1] (index 0 is the
embedding output), the same convention MultiLayerActivationSteerer uses.

IMPORTANT: all of these rely on PyTorch forward hooks / per-module state on
the decoder blocks. Unsloth's FastLanguageModel.for_inference() replaces the
per-token decode step with a hand-written loop that calls each block's
self_attn / mlp directly and never calls the block's forward(), so block
hooks fire on the prefill call only. Models used with these helpers must be
loaded with plain `transformers` (see load_generation_model_and_tokenizer in
utils.py).
"""

import re
from contextlib import contextmanager
from typing import Iterable, List, Optional, Union

import torch

_LAYER_LIST_PATHS = (
    "model.layers",              # Llama / Qwen2 / Mistral (plain HF)
    "base_model.model.model.layers",  # PEFT-wrapped HF model
    "model.model.layers",
    "transformer.h",
    "gpt_neox.layers",
)

NONE_LAYER = "none"   # label for the control run: nothing turned off


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    for path in _LAYER_LIST_PATHS:
        cur = model
        for part in path.split("."):
            if not hasattr(cur, part):
                break
            cur = getattr(cur, part)
        else:
            if isinstance(cur, torch.nn.ModuleList):
                return cur
    raise ValueError("Could not find the decoder layer list on this model.")


def num_decoder_layers(model_name_or_model) -> int:
    if isinstance(model_name_or_model, torch.nn.Module):
        return len(get_decoder_layers(model_name_or_model))
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_name_or_model)
    cfg = getattr(cfg, "text_config", cfg)
    return int(cfg.num_hidden_layers)


def parse_layer_spec(spec: str, num_layers: int) -> List[Union[int, str]]:
    """"all" -> none + 0..L-1 ; "none,0-3,7" -> [none, 0, 1, 2, 3, 7].

    "all" includes the `none` control run (nothing turned off) on purpose:
    per-layer results are only comparable to a baseline generated with the
    same loader/decoding settings, not to the older Unsloth runs.
    Use "layers" for 0..L-1 without the control.
    """
    out: List[Union[int, str]] = []
    for tok in str(spec).replace(" ", "").split(","):
        if not tok:
            continue
        if tok == "all":
            out.append(NONE_LAYER)
            out.extend(range(num_layers))
        elif tok == "layers":
            out.extend(range(num_layers))
        elif tok == NONE_LAYER:
            out.append(NONE_LAYER)
        elif re.fullmatch(r"\d+-\d+", tok):
            a, b = map(int, tok.split("-"))
            out.extend(range(a, b + 1))
        elif re.fullmatch(r"\d+", tok):
            out.append(int(tok))
        else:
            raise ValueError(f"Bad layer spec token '{tok}' in '{spec}'")
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    for x in uniq:
        if x != NONE_LAYER and not (0 <= x < num_layers):
            raise ValueError(f"Layer {x} out of range for a model with {num_layers} layers")
    return uniq


# --------------------------------------------------------------------------- #
# Paths (the layouts requested for the causal turn-off experiment)
# --------------------------------------------------------------------------- #

def causal_response_path(adapt_method: str, model_name: str, layer) -> str:
    return f"response/{adapt_method}/causal/{model_name}/turnoff/layer_{layer}.csv"


def causal_eval_path(adapt_method: str, model_name: str, layer) -> str:
    return f"eval/{adapt_method}/causal/{model_name}/turnoff/layer_{layer}.csv"


# --------------------------------------------------------------------------- #
# prompt: bypass a whole block
# --------------------------------------------------------------------------- #

@contextmanager
def bypass_block(model: torch.nn.Module, layer_idx: Optional[int]):
    """Within the context, block `layer_idx` returns its input unchanged.

    The block still runs (so its KV-cache slot is filled and the cache
    bookkeeping stays consistent); only its output is discarded. Handles
    both block return conventions: a bare tensor (transformers >= 4.56) and
    a (hidden_states, ...) tuple (older versions).
    """
    if layer_idx is None or layer_idx == NONE_LAYER:
        yield
        return

    block = get_decoder_layers(model)[layer_idx]

    def _hook(module, args, kwargs, out):
        h_in = args[0] if args else kwargs["hidden_states"]
        if torch.is_tensor(out):
            return h_in
        if isinstance(out, (tuple, list)):
            return (h_in, *out[1:])
        return out

    handle = block.register_forward_hook(_hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


# --------------------------------------------------------------------------- #
# lora: zero the adapter on one block
# --------------------------------------------------------------------------- #

def _lora_modules_in_block(block: torch.nn.Module):
    for name, mod in block.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
            yield name, mod


@contextmanager
def disable_lora_layer(model: torch.nn.Module, layer_idx: Optional[int]):
    """Within the context, every LoRA module inside block `layer_idx` has its
    scaling set to 0, i.e. W x + 0 * B A x = W x (the base weight only).
    Requires an UNMERGED PeftModel (see load_lora_unmerged in model_utils);
    after merge_and_unload() there is no adapter left to switch off."""
    if layer_idx is None or layer_idx == NONE_LAYER:
        yield
        return

    block = get_decoder_layers(model)[layer_idx]
    saved = []
    for name, mod in _lora_modules_in_block(block):
        saved.append((mod, dict(mod.scaling)))
        for k in mod.scaling:
            mod.scaling[k] = 0.0
    if not saved:
        raise RuntimeError(
            f"No LoRA modules found in block {layer_idx}. Is the model an unmerged "
            f"PeftModel, and was layer {layer_idx} among the adapter's targets?"
        )
    try:
        yield
    finally:
        for mod, sc in saved:
            mod.scaling.clear()
            mod.scaling.update(sc)


def count_lora_modules_per_layer(model: torch.nn.Module) -> List[int]:
    return [sum(1 for _ in _lora_modules_in_block(b)) for b in get_decoder_layers(model)]
