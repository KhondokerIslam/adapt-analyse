"""Causal layer turn-off sweep: generation stage.

Loads the participant model ONCE, then for every requested layer turns that
one layer off, generates responses to the eval questions with the same
settings the method's own script uses, and saves them to

    response/{adapt_method}/causal/{model_name}/turnoff/layer_{layer}.csv

What "turn off" means per method (see util/causal/layer_off.py):
    prompt : block i is bypassed (output := input)
    steer  : every block is steered except block i; vectors are added at the last
             prompt token and at every generated token (--positions response, the default)
    lora   : the adapter (trained on all layers) is zeroed on block i

Layer labels: 0..L-1 are 0-based block indices; `none` is the control run
with nothing turned off. It is generated with the same loader and decoding
settings as the per-layer runs, so compare per-layer scores against
layer_none, not against older runs (which used Unsloth, see below).

Generation uses plain `transformers`, not Unsloth: Unsloth's inference mode
decodes through a custom loop that never calls the decoder blocks'
forward(), so block hooks (steering, bypass) would only apply to the prompt.

Defaults (override with flags):
    lora   adapter : adapters/{model_name}
    steer  vectors : vectors/{model_name}/response_avg_diff_incremental.pt
Inputs: `prompt` = system instruction + user turn; `steer` and `lora` = user turn only (they extend Base).

Examples:
    python causal_turnoff.py --adapt_method prompt --model_name meta-llama/Llama-3.1-8B-Instruct
    python causal_turnoff.py --adapt_method steer  --model_name meta-llama/Llama-3.1-8B-Instruct --layers none,0-7
    python causal_turnoff.py --adapt_method lora   --model_name meta-llama/Llama-3.1-8B-Instruct --layers 8-15
"""

import argparse
import json
import os
import time
from contextlib import nullcontext

import pandas as pd
import torch

from util.causal.layer_off import (
    NONE_LAYER,
    bypass_block,
    causal_response_path,
    count_lora_modules_per_layer,
    disable_lora_layer,
    num_decoder_layers,
    parse_layer_spec,
)
from utils import (
    build_prompt_messages,
    generate_responses_batched_generation,
    load_generation_model_and_tokenizer,
    save_responses,
)

METHODS = ("prompt", "steer", "lora")


def default_lora_path(model_name: str) -> str:
    return f"adapters/{model_name}"      # written by train_lora.py


# --------------------------------------------------------------------------- #
# Inputs: the same question sets / message shapes the method scripts use
# --------------------------------------------------------------------------- #

def build_sets_and_messages(args):
    """Returns (sets_df, messages_list). sets_df has one row per question."""
    with open(args.support_read_dir, "r", encoding="utf-8") as f:
        support = json.load(f)
    questions = support.get("eval_questions", [])
    # Only Prompting carries the instruction. DiffMean and LoRA extend Base.
    instruction = support["instruction"][0]["pos"] if args.adapt_method == "prompt" else None
    sets = pd.DataFrame({"instruction": [instruction] * len(questions), "question": questions})
    messages = [build_prompt_messages(instruction, q) for q in questions]
    return sets, messages


# --------------------------------------------------------------------------- #
# Model + per-method generate function
# --------------------------------------------------------------------------- #

def load_participant(args):
    if args.adapt_method == "lora":
        from util.lora.model_utils import load_lora_unmerged

        # Base = --model_name, so LoRA runs on exactly the same base weights as prompt/steer.
        model, tokenizer = load_lora_unmerged(args.lora_path, base_model=args.model_name)
        counts = count_lora_modules_per_layer(model)
        print(f"LoRA modules per block: {counts}")
        return model, tokenizer

    return load_generation_model_and_tokenizer(args.model_name, load_in_4bit=args.load_in_4bit)


def make_generate_fn(args, model, tokenizer):
    """Returns gen(messages_list, layer) -> list[str] running under that
    layer's turn-off intervention."""
    m = args.adapt_method

    if m == "prompt":
        # prompt.py --instruction: greedy, batched, max_new_tokens default from config.
        def gen(messages_list, layer):
            with bypass_block(model, layer):
                return generate_responses_batched_generation(
                    model, tokenizer, messages_list,
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                )
        return gen

    if m == "steer":
        from steer import generate_steered_responses, get_coeff_for_model

        vectors = torch.load(args.vector_path, map_location="cpu")
        coeff = get_coeff_for_model(args.model_name)
        print(f"steering vectors {tuple(vectors.shape)} from {args.vector_path}, "
              f"coeff={coeff}, positions={args.positions}")

        # steer.py adapt settings: sampling T=1, top_p=1.
        def gen(messages_list, layer):
            skip = None if layer == NONE_LAYER else [layer]
            return generate_steered_responses(
                model, tokenizer, messages_list, vectors, coeff=coeff,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens or 500,
                min_new_tokens=1, temperature=1.0, top_p=1.0,
                positions=args.positions, skip_layers=skip,
            )
        return gen

    if m == "lora":
        from lora import generate_lora_responses

        # lora.py settings: sampling T=1, top_p=1.
        def gen(messages_list, layer):
            with disable_lora_layer(model, layer):
                return generate_lora_responses(
                    model, tokenizer, messages_list,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens or 500,
                    min_new_tokens=1, temperature=1.0, top_p=1.0,
                )
        return gen

    raise ValueError(f"Unknown adapt_method {m}")


# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description="Causal turn-off sweep (generation).")
    p.add_argument("--adapt_method", required=True, choices=METHODS)
    p.add_argument("--model_name", required=True, help="Participant base model id; names the output folder.")
    p.add_argument("--layers", default="all",
                   help="'all' (= none + every block), 'layers' (every block), or e.g. 'none,0-7,12'.")
    p.add_argument("--support_read_dir", default="configs/support.json")
    p.add_argument("--vector_path", default=None, help="steer: default vectors/{model_name}/response_avg_diff_incremental.pt")
    p.add_argument("--positions", default="response", choices=["response", "last_prompt"],
                   help="steer: response (default) = the last prompt token and every generated token; "
                        "last_prompt = only the last prompt token")
    p.add_argument("--lora_path", default=None,
                   help="lora: default adapters/{model_name}")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=None,
                   help="Default: config.max_new_tokens for prompt, 500 for steer/lora")
    p.add_argument("--seed", type=int, default=0,
                   help="Re-seeded before every layer so sampled methods differ only by the intervention")
    p.add_argument("--load_in_4bit", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Regenerate layers whose CSV already exists")
    args = p.parse_args()

    args.vector_path = args.vector_path or f"vectors/{args.model_name}/response_avg_diff_incremental.pt"
    args.lora_path = args.lora_path or default_lora_path(args.model_name)
    if args.adapt_method == "steer" and not os.path.isfile(args.vector_path):
        p.error(f"steering vectors not found: {args.vector_path}")
    if args.adapt_method == "lora" and not os.path.isdir(args.lora_path):
        p.error(f"LoRA adapter dir not found: {args.lora_path} (pass --lora_path)")

    layers = parse_layer_spec(args.layers, num_decoder_layers(args.model_name))
    todo = [l for l in layers
            if args.overwrite or not os.path.exists(causal_response_path(args.adapt_method, args.model_name, l))]
    print(f"[{args.adapt_method}] layers requested: {layers}")
    print(f"[{args.adapt_method}] to generate (missing or --overwrite): {todo}")
    if not todo:
        return

    sets, messages_list = build_sets_and_messages(args)
    model, tokenizer = load_participant(args)
    assert num_decoder_layers(model) == num_decoder_layers(args.model_name)
    gen = make_generate_fn(args, model, tokenizer)

    for layer in todo:
        t0 = time.time()
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        responses = gen(messages_list, layer)

        out = sets.copy()
        out["adapt_method"] = args.adapt_method
        out["turnoff_layer"] = layer
        save_path = causal_response_path(args.adapt_method, args.model_name, layer)
        save_responses(out, responses, [str(m) for m in messages_list], save_path)
        print(f"[{args.adapt_method}] layer {layer}: {len(responses)} responses -> {save_path} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
