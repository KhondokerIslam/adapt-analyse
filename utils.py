import fcntl

import json
import re
from pathlib import Path
from typing import Callable, List, Dict, Any, Optional, Union
from tqdm import tqdm

import pandas as pd

from config import config

# --------------------------------------------------------------------------- #
# Existing Eval Prompt Loading
# --------------------------------------------------------------------------- #

def get_eval_prompt(score_type):

    with open("configs/support.json", "r", encoding="utf-8") as f:
            support_data = json.load(f)
            
    return support_data["eval_prompt"][0][score_type]


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def load_model_and_tokenizer(model_id, load_in_4bit: bool = False):
    from unsloth import FastLanguageModel
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_id,
        dtype=None,
        device_map="auto",
        load_in_4bit=load_in_4bit,
        token=config.hf_token,
        max_seq_length=config.max_seq_length,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def load_generation_model_and_tokenizer(model_id: str, load_in_4bit: bool = False):
    """Plain-`transformers` loader for generation under per-layer hooks.

    Not Unsloth: FastLanguageModel.for_inference() decodes every token after
    the first through a custom loop that calls each block's self_attn/mlp
    directly, so forward hooks registered on decoder blocks (steering
    vectors, layer bypass) only fire on the prefill call and are silently
    skipped for every generated token. HF's own generate() calls each
    block's forward() on every step, so hooks apply to the whole response.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    quantization_config = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=config.hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        token=config.hf_token,
    )
    model.eval()
    return model, tokenizer


def load_judge_model_and_tokenizer(
    model_id: str,
    load_in_4bit: bool = False,
    max_memory_gib: Optional[float] = None,
):
    """Loader for LLM-as-a-judge scoring only (no LoRA/training involved).
 
    Unsloth's FastLanguageModel patches attention/RMSNorm with custom Triton
    kernels tuned for single-GPU execution. A 70B judge under
    device_map="auto" gets sharded across multiple GPUs, and accelerate's
    AlignDevicesHook then calls those custom kernels across a device
    boundary - this is the "illegal memory access" failure mode. Since
    judging is just greedy generation with no backward pass, plain
    `transformers` gives up nothing here and sidesteps that failure mode
    entirely.
 
    `device_map="auto"` shards layers across every visible GPU within this
    one process - no torch.distributed/NCCL/DDP setup is needed, since this
    is pipeline-model-parallelism, not multi-process data-parallelism.
 
    `max_memory_gib`, if given, caps how much of each GPU's memory
    `device_map="auto"` is allowed to fill with model weights, leaving the
    rest free for the KV-cache/activation memory that batched `generate()`
    calls need. Without this, "auto" balances purely on static weight size
    and can leave too little headroom for batch_size > 1 decoding, causing
    an OOM on whichever GPU holds the heaviest shard.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
 
    quantization_config = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
 
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
 
    max_memory = None
    if max_memory_gib is not None:
        n_gpus = torch.cuda.device_count()
        max_memory = {i: f"{max_memory_gib}GiB" for i in range(n_gpus)}
 
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=config.hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        max_memory=max_memory,
        token=config.hf_token,
    )
    model.eval()
 
    if hasattr(model, "hf_device_map"):
        n_devices = len(set(model.hf_device_map.values()))
        print(f"Judge model sharded across {n_devices} device(s):")
        for module_name, device in model.hf_device_map.items():
            print(f"  {module_name}: {device}")
 
    return model, tokenizer

# --------------------------------------------------------------------------- #
# Basic Jsonl loader
#
# used in lora training.py
# copied from: https://github.com/safety-research/persona_vectors/blob/main/utils.py
# --------------------------------------------------------------------------- #

def load_jsonl(file_id):
    with open(file_id, "r") as f:
        return [json.loads(line) for line in f.readlines() if line.strip()]

# --------------------------------------------------------------------------- #
# Instruction set builders
#
# All adaption requires to pd format to run the inference
# This function allows to make the bridge from json to pandas
# --------------------------------------------------------------------------- #

QUESTION_LOADERS: Dict[str, Callable[..., List[str]]] = {}

def register_loader(name: str):
    def deco(fn):
        QUESTION_LOADERS[name] = fn
        return fn
    return deco


def _limit(items: List[str], limit: Optional[int]) -> List[str]:
    # None -> keep everything
    return items if limit is None else items[:limit]


@register_loader("support")
def load_from_support(path: str, version: str, limit: Optional[int]) -> List[str]:
    """Reads `{version}_questions` from support.json (e.g. extract_questions)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    key = f"{version}_questions"
    if key not in data:
        raise KeyError(f"'{key}' not found in {path}. Keys: {list(data)}")
    return _limit(data[key], limit)


@register_loader("jsonl_user")
def load_user_turns_from_jsonl(path: str, version: str, limit: Optional[int]) -> List[str]:
    """Chat-format jsonl; keeps only content of messages with role == 'user'."""
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for msg in row.get("messages", []):
                if msg.get("role") == "user":
                    questions.append(msg["content"])
            if limit is not None and len(questions) >= limit:
                break
    return _limit(questions, limit)


def build_csv(
    read_dir: str,
    instruction_type: str,
    version: str,
    question_source: str = "support",
    question_path: Optional[str] = None,
    num_questions: Optional[int] = None,   # None -> whole set
) -> pd.DataFrame:
    with open(read_dir, "r", encoding="utf-8") as f:
        data = json.load(f)
    instruction_text = data["instruction"][0][instruction_type]

    if question_source not in QUESTION_LOADERS:
        raise ValueError(f"Unknown question_source '{question_source}'. Available: {list(QUESTION_LOADERS)}")
    if question_source != "support" and question_path is None:
        raise ValueError(f"--question_path is required for question_source '{question_source}'")

    path = question_path or read_dir
    questions = QUESTION_LOADERS[question_source](path, version, num_questions)
    if not questions:
        raise ValueError(f"No questions loaded from {path} (source='{question_source}', version='{version}')")

    return pd.DataFrame({"instruction": instruction_text, "question": questions})

# --------------------------------------------------------------------------- #
# Message builders
#
# prompt.py  -> instruction is injected as its own "system" turn (a specific
#               chat-template key), question is the sole "user" turn.
# icl.py     -> demonstrations become their own prior user/assistant turns;
#               nothing is concatenated into a single "content" string.
# eval.py    -> the eval_prompt template already embeds the question/answer
#               markers itself, so the filled-in template becomes the sole
#               "user" turn (no separate system turn is used here, since the
#               instruction and the question+answer are all one template).
# --------------------------------------------------------------------------- #

def build_prompt_messages(instruction: Any, question: str) -> List[Dict[str, str]]:
    """Build chat messages for the `prompt` adaptation method.

    The instruction (if present) is placed as the system message content,
    i.e. initialized at the "system" key of the chat template, rather than
    being folded into the user turn's content.
    """
    messages: List[Dict[str, str]] = []

    if instruction is not None and not (isinstance(instruction, float) and pd.isna(instruction)):
        instruction_str = str(instruction).strip()
        if instruction_str:
            messages.append({"role": "system", "content": instruction_str})

    messages.append({"role": "user", "content": str(question)})
    return messages


def parse_demonstrations(raw: Any) -> List[Dict[str, str]]:
    """Parse the `demonstrations` cell of an icl.csv row.

    Expected format: a JSON string encoding a list of objects, e.g.
        '[{"question": "2+2?", "answer": "4"}, {"question": "3+3?", "answer": "6"}]'
    Returns an empty list if the cell is missing/blank.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []

    raw_str = str(raw).strip()
    if not raw_str:
        return []

    demonstrations = json.loads(raw_str)
    if not isinstance(demonstrations, list):
        raise ValueError("`demonstrations` cell must decode to a JSON list of {question, answer} objects.")
    return demonstrations


def build_icl_messages(demonstrations: List[Dict[str, str]], question: str) -> List[Dict[str, str]]:
    """Build chat messages for the `icl` (in-context learning) adaptation method.

    Each demonstration becomes its own user/assistant turn pair *before* the
    real question - i.e. injected as separate messages in the chat template,
    not appended into a single message's content field.
    """
    messages: List[Dict[str, str]] = []

    for demo in demonstrations:
        demo_question = demo.get("question", "")
        demo_answer = demo.get("response", "")
        messages.append({"role": "user", "content": str(demo_question)})
        messages.append({"role": "assistant", "content": str(demo_answer)})

    messages.append({"role": "user", "content": str(question)})
    return messages


def build_eval_messages(question: str, response: str, template: str) -> List[Dict[str, str]]:
    """Build chat messages for the LLM-as-a-judge evaluation call.

    `config.eval_prompt` is a single template string that already embeds the
    instruction plus the `{question}`/`{answer}` markers (see eval_prompt.py).
    Because everything - instruction, question, and answer - is meant to live
    inside one templated block, the filled-in template is sent as the sole
    "user" turn rather than split across a system + user turn.
    """
    
    filled = template.format(question=str(question), answer=str(response))
    return [{"role": "user", "content": filled}]

# --------------------------------------------------------------------------- #
# lora model checks:
# perhaps in training.py
# --------------------------------------------------------------------------- #

# def is_peft_model(model):
#     is_peft = isinstance(model.active_adapters, list) and len(model.active_adapters) > 0
#     try:
#         is_peft = is_peft or len(model.active_adapters()) > 0
#     except:
#         pass
#     return is_peft

# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #

def generate_response(model, tokenizer, messages: List[Dict[str, str]], max_new_tokens: int = None) -> str:
    if max_new_tokens is None:
        max_new_tokens = config.max_new_tokens

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id or tokenizer.pad_token_id,
    )

    generated_tokens = output[0][input_ids.shape[-1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return response.strip()

def generate_responses_batched_generation(model, tokenizer, messages_list, max_new_tokens=None, batch_size=16):
    
    import torch
    
    if max_new_tokens is None:
        max_new_tokens = config.max_new_tokens

    tokenizer.padding_side = "left"              # required for decoder-only batching
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_list
    ]

    # Sort by length (longest first) to minimise padding and surface OOM early
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    results = [None] * len(prompts)

    for start in tqdm(range(0, len(order), batch_size), desc="generate"):
        idx = order[start:start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)

        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
        for i, t in zip(idx, texts):
            results[i] = t.strip()

    return results   # original order restored


def generate_responses_batch(
    model,
    tokenizer,
    messages_list: List[List[Dict[str, str]]],
    max_new_tokens: int = None,
    batch_size: int = 8,
) -> List[str]:
    """Batched counterpart to `generate_response`.

    Renders each conversation to a prompt string via the chat template, then
    tokenizes a whole batch at once with left-padding (required for
    decoder-only generation, so every sequence's *last* real token lines up
    at the same position) and runs one `model.generate` call per batch
    instead of one per row. For small eval sets (tens of rows) on a large
    judge model, this cuts most of the per-call Python/CUDA-launch overhead
    that dominates when max_new_tokens is small (e.g. 5).
    """
    if max_new_tokens is None:
        max_new_tokens = config.max_new_tokens

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    all_responses: List[str] = []
    try:
        for start in range(0, len(messages_list), batch_size):
            batch = messages_list[start:start + batch_size]

            prompts = [
                tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in batch
            ]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)

            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

            input_len = encoded["input_ids"].shape[1]
            for row_ids in output:
                generated_tokens = row_ids[input_len:]
                text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
                all_responses.append(text.strip())
    finally:
        tokenizer.padding_side = original_padding_side

    return all_responses


# --------------------------------------------------------------------------- #
# Judge output -> score parsing
#
# All three target judges (Llama-3.3-70B-Instruct, Qwen2.5-72B-Instruct,
# Llama-3.1-70B-Instruct) are instructed with the same eval_prompt, which
# asks for either the literal string "REFUSAL" or a bare integer 0-100.
# In practice they all wrap that literal in the same handful of ways (extra
# whitespace, markdown emphasis, "Score: 45", a trailing "/100", etc.), so
# one shared parser covers all three - no need to special-case per model.
#
# Returns:
#   - "REFUSAL"      if the judge indicated a refusal
#   - an int 0-100   if a valid score could be recovered
#   - None           if nothing usable could be extracted (caller should log it)
# --------------------------------------------------------------------------- #

_NUMBER_RE = re.compile(r"(?<!\d)(100|[0-9]{1,2})(?!\d)")


def parse_judge_score(raw_output: str) -> Optional[Union[int, str]]:
    text = raw_output.strip().strip("*").strip()

    if "REFUSAL" in text.upper():
        return "REFUSAL"

    # Drop a trailing "/100" style suffix so it isn't read as two numbers.
    text = re.sub(r"/\s*100\b", "", text)

    for match in _NUMBER_RE.finditer(text):
        val = int(match.group(1))
        if 0 <= val <= 100:
            return val

    return None


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #

def save_responses(sets: pd.DataFrame, responses: List[str], messages_list:List[str], save_dir: str) -> None:
    out_df = sets.copy()
    out_df["chat_template"] = messages_list
    out_df["response"] = responses

    out_path = Path(save_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)


def same_text(a, b) -> bool:
    """Row-wise equality of two text columns, ignoring whitespace changes of a CSV round trip."""
    norm = lambda s: s.fillna("").astype(str).str.split().str.join(" ").tolist()
    return norm(a) == norm(b)


def save_scores(responses: pd.DataFrame, scores: List[Any], col_to_change: str, save_dir: str) -> None:
    out_path = Path(save_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Multiple judges (different --judge_number, --judge_model_name) can
    # target this same save_dir concurrently (e.g. as sibling Slurm array
    # tasks). Without locking, two jobs can both read the file before either
    # has written, then whichever writes last silently drops the other
    # judge's column. The lock file makes the read-merge-write atomic across
    # processes; the empty file itself is only ever used as a lock handle.
    lock_path = out_path.with_suffix(out_path.suffix + ".lock")
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            if out_path.exists():
                # Merge into whatever's on disk *right now* - not the
                # `responses` snapshot this process started with - so we
                # don't clobber columns another concurrent judge just added.
                out_df = pd.read_csv(out_path)
                if len(out_df) != len(scores):
                    raise ValueError(
                        f"Row count mismatch: existing {out_path} has {len(out_df)} rows, "
                        f"but {len(scores)} scores were computed. Refusing to overwrite."
                    )
                # The merge below keeps the text already in the file. If that text is
                # from an older run, the new scores would sit next to old responses.
                if "response" in out_df.columns and "response" in responses.columns \
                        and not same_text(out_df["response"], responses["response"]):
                    raise ValueError(
                        f"{out_path} holds different responses than the ones just scored. "
                        f"Move or delete it, then score again."
                    )
            else:
                out_df = responses.copy()

            # Assigning an existing column name updates it in place;
            # assigning a new one appends it at the end - exactly what we want.
            out_df[col_to_change] = scores
            out_df.to_csv(out_path, index=False)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def log_unparsed(unparsed_rows: List[Dict[str, Any]], save_dir: str) -> Optional[Path]:
    """Write rows whose score couldn't be reliably extracted to a .log file
    next to `save_dir`, one JSON object per line, for manual review."""
    if not unparsed_rows:
        return None

    log_path = Path(save_dir).with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        for row in unparsed_rows:
            f.write(json.dumps(row) + "\n")
    return log_path


# --------------------------------------------------------------------------- #
# Model loading, adapt_method-aware
#
# For "prompt"/"icl" the base model IS what generated the responses - only
# the input text differs, so the plain base model is correct to extract from.
# For "lora" the model was actually changed before generation (the adapter
# was merged in), so extraction has to load that same merged model or the
# hidden states won't correspond to what actually produced the response.
# --------------------------------------------------------------------------- #

def load_extraction_model_and_tokenizer(
    model_name: str,
    adapt_method: str,
    lora_path: Optional[str] = None,
    load_in_4bit: bool = False,
):
    if adapt_method == "lora":
        if not lora_path:
            raise ValueError(
                "--lora_path is required when --adapt_method lora - pass the same "
                "path you gave lora.py's --lora_path for this run, so the exact "
                "adapter/checkpoint that generated the responses gets merged in "
                "before extraction."
            )
        # The loader lora.py generates with, so extraction sees the same weights.
        import torch
        from util.lora.model_utils import load_lora_merged

        model, tokenizer = load_lora_merged(lora_path, base_model=model_name, dtype=torch.bfloat16)
        model.config.output_hidden_states = True
        model.eval()
        return model, tokenizer

    if adapt_method.split("/")[0] == "steer":
        # diffmean's intervention is a runtime forward hook, not merged
        # weights (unlike lora), so the model to load is just the plain base
        # model - the hook itself gets applied per-row in
        # extract_full_hidden_states_for_row via the `steering` argument.
        return load_hidden_state_model_and_tokenizer(model_name, load_in_4bit=load_in_4bit)

    # "prompt", "icl": plain base model is what generated the responses.
    return load_hidden_state_model_and_tokenizer(model_name, load_in_4bit=load_in_4bit)


# --------------------------------------------------------------------------- #
# Model loading (hidden-state extraction only - no LoRA/training involved)
# --------------------------------------------------------------------------- #

def load_hidden_state_model_and_tokenizer(model_id: str, load_in_4bit: bool = False):
    """Loader for hidden-state extraction.

    Same reasoning as `load_judge_model_and_tokenizer`: plain `transformers`
    instead of Unsloth's FastLanguageModel, since Unsloth's Triton kernels are
    tuned for single-GPU generation and this is just a forward pass (no
    generate(), no backward pass) that may get sharded across GPUs via
    device_map="auto".
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    quantization_config = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=config.hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        output_hidden_states=True,
        token=config.hf_token,
    )
    model.eval()
    return model, tokenizer


# --------------------------------------------------------------------------- #
# Message reconstruction from a saved responses.csv row
#
# `save_responses` (above) stores the exact chat messages used at generation
# time in the "chat_template" column (a stringified list of {"role","content"}
# dicts). We prefer that over rebuilding, since it's guaranteed to match what
# actually produced `response`. If it's missing (e.g. hand-written CSV), we
# fall back to reconstructing it the same way prompt.py / icl.py did.
# --------------------------------------------------------------------------- #

def load_messages_from_row(row: "pd.Series", adapt_method: str) -> List[Dict[str, str]]:
    raw = row.get("chat_template", None)
    if raw is not None and not (isinstance(raw, float) and pd.isna(raw)):
        try:
            import ast
            parsed = ast.literal_eval(str(raw))
            if isinstance(parsed, list) and all(isinstance(m, dict) for m in parsed):
                return parsed
        except (ValueError, SyntaxError):
            pass  # fall through to reconstruction

    if adapt_method == "icl":
        demonstrations = parse_demonstrations(row.get("demonstrations"))
        return build_icl_messages(demonstrations, row["question"])

    # "prompt", "steer", and "lora" all share the same system+user turn shape;
    # steering vectors and LoRA adapters act on the model/activations, not on
    # the prompt structure itself.
    return build_prompt_messages(row.get("instruction"), row["question"])


# --------------------------------------------------------------------------- #
# Steering-aware hooking for extraction ("steer" / diffmean adapt_method)
#
# steer.py's ActivationSteerer keys positions="response" off `t[:, -1, :]`,
# which is only correct because HF's cached generate() calls the model once
# per response token (t.shape[1] == 1 after the first, full-prompt call).
# Our extraction does one full teacher-forced pass over prompt+response
# together, so `t[:, -1, :]` there would only be the very last response
# token, not every position that was actually steered during generation.
#
# Across the real generation, the steered positions were: the last prompt
# token (steered on generate()'s first, full-prompt call, since that
# position predicts the first response token), then every response token
# except the last one (each steered when it was itself the single cached
# input token for the *next* forward call). That's the span
# [prompt_len - 1, total_len - 1) in a single full sequence. We reproduce
# that exact set of positions here instead of "last position of this call".
# --------------------------------------------------------------------------- #

def _make_extraction_span_steerer_cls():
    """Lazy import so activation_steering.py is only required when the
    'steer' adapt_method is actually used."""
    
    import torch
    from util.steer.activation_steering import ActivationSteerer

    class ExtractionSpanSteerer(ActivationSteerer):
        """Same layer-hooking machinery (and vector validation) as
        ActivationSteerer, but steers an explicit [start, end) span of
        sequence positions instead of inferring positions from the shape of
        each incremental-decoding forward call."""

        def __init__(self, model, steering_vector, *, coeff, layer_idx, span, debug=False):
            super().__init__(
                model, steering_vector, coeff=coeff, layer_idx=layer_idx,
                positions="all", debug=debug,  # placeholder; _hook_fn below is fully overridden
            )
            self.span = span  # (start, end) half-open, in sequence-position units

        def _hook_fn(self, module, ins, out):
            start, end = self.span
            steer = self.coeff * self.vector

            def _add(t):
                t2 = t.clone()
                t2[:, start:end, :] += steer.to(t.device)
                return t2

            if torch.is_tensor(out):
                return _add(out)
            if isinstance(out, (tuple, list)) and torch.is_tensor(out[0]):
                return (_add(out[0]), *out[1:])
            return out

    return ExtractionSpanSteerer


def multi_layer_extraction_steerer(model, vectors, *, coeff: float, span):
    """Context manager: hooks every transformer block (matching
    MultiLayerActivationSteerer's layer_idx -> vectors[layer_idx + 1]
    convention: index 0 of `vectors` is the embedding output, which has no
    block to hook and is therefore left untouched) and adds
    coeff * vectors[layer_idx + 1] over `span` of sequence positions at each
    block's output, for the duration of one forward pass.
    """
    from contextlib import ExitStack

    if vectors.ndim != 2:
        raise ValueError(f"Expected a (num_layers + 1, hidden_size) tensor, got shape {tuple(vectors.shape)}")

    ExtractionSpanSteerer = _make_extraction_span_steerer_cls()
    stack = ExitStack()
    num_layers = vectors.shape[0] - 1
    for layer_idx in range(num_layers):
        stack.enter_context(
            ExtractionSpanSteerer(
                model, vectors[layer_idx + 1], coeff=coeff, layer_idx=layer_idx, span=span,
            )
        )
    return stack


# --------------------------------------------------------------------------- #
# Per-row hidden-state extraction
#
# No pooling: we keep every response-token position at every layer, since
# downstream analysis (trajectory / displacement statistics across
# generation steps) needs the full sequence, not a single summary vector.
# --------------------------------------------------------------------------- #

def extract_full_hidden_states_for_row(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    response: str,
    steering: Optional[Dict[str, Any]] = None,
):
    """Return (hidden_states, response_token_ids) for one row, or None if the
    response is empty/degenerate.

    hidden_states: (num_layers+1, num_response_tokens, hidden_dim) bfloat16
                   tensor - hidden_states[0] is the embedding layer output,
                   hidden_states[k] is the output of transformer layer k.
                   Only response-token positions are kept (prompt positions
                   are sliced off).
    response_token_ids: (num_response_tokens,) int64 tensor - the token ids
                   those positions correspond to, in order.

    `steering`, if given, is {"vectors": (num_layers+1, hidden_size) tensor,
    "coeff": float, "positions": "every_token" (default) | "response" | "last_prompt"} - the same vectors/coeff steer.py used at generation
    time for this model - and the forward pass is run under the equivalent
    per-block steering hook (see multi_layer_extraction_steerer above) so
    the extracted hidden states reflect the model that actually produced
    the response, not the plain unsteered base model.
    """
    import torch

    device = model.device

    # Tokenize prompt-only (through the assistant header, no content) to find
    # the boundary between prompt tokens and response tokens.
    # return_dict=True is explicit here because apply_chat_template's return
    # type when tokenize=True + return_tensors is set has varied across
    # transformers versions (bare tensor vs. BatchEncoding) - forcing the
    # dict form and pulling "input_ids" out is stable across versions.
    prompt_encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    ).to(device)
    prompt_ids = prompt_encoded["input_ids"]

    full_messages = messages + [{"role": "assistant", "content": str(response)}]
    full_encoded = tokenizer.apply_chat_template(
        full_messages, tokenize=True, add_generation_prompt=False,
        return_tensors="pt", return_dict=True,
    ).to(device)
    full_ids = full_encoded["input_ids"]

    prompt_len = prompt_ids.shape[-1]
    total_len = full_ids.shape[-1]
    if total_len <= prompt_len:
        return None  # empty/degenerate response, nothing to extract

    steer_ctx = None
    if steering is not None:
        # Must match the positions steer.py steered during generation.
        # "last_prompt": only the last prompt token.
        # "response": last prompt token + every response token but the last.
        positions = steering.get("positions", "every_token")
        if positions == "last_prompt":
            span = (prompt_len - 1, prompt_len)
        elif positions == "response":
            span = (prompt_len - 1, total_len - 1)
        elif positions == "every_token":
            # Position T and every later one, including the closing template tokens. Leaving
            # only the final token unsteered would add one artificial outlier per response,
            # which distorts the deltas and collapses PR / ER.
            span = (prompt_len - 1, total_len)
        else:
            raise ValueError(f"Unsupported steering positions for extraction: {positions}")
        steer_ctx = multi_layer_extraction_steerer(
            model, steering["vectors"], coeff=steering["coeff"], span=span,
        )

    with torch.no_grad():
        if steer_ctx is not None:
            with steer_ctx:
                out = model(**full_encoded, output_hidden_states=True)
        else:
            out = model(**full_encoded, output_hidden_states=True)

    # out.hidden_states: tuple(num_layers+1) of (1, seq_len, hidden_dim)
    hs = torch.stack(out.hidden_states, dim=0)          # (L+1, 1, seq_len, H)
    hs = hs[:, 0, prompt_len:, :]                        # (L+1, resp_len, H)
    hs = hs.to(torch.bfloat16).contiguous().cpu()

    response_token_ids = full_ids[0, prompt_len:].contiguous().cpu()

    return hs, response_token_ids


# --------------------------------------------------------------------------- #
# Saving hidden states (safetensors, not pickle - safe to share on the Hub)
#
# Response length varies per row, so rows can't be stacked into one dense
# tensor. Each row gets its own named entry instead - safetensors is just a
# flat {name: tensor} map, and tensors don't need matching shapes.
# --------------------------------------------------------------------------- #

def save_hidden_states(
    per_row: List[Any],
    kept_rows: pd.DataFrame,
    save_dir: str,
    model_name: str,
    adapt_method: str,
    tokenizer,
) -> Path:
    """`per_row` is a list of (hidden_states, response_token_ids) tuples, one
    per kept row, aligned by position with `kept_rows`.

    Writes:
      - hidden_states.safetensors  : keys "hidden_states_{i}", "input_ids_{i}"
      - metadata.csv                : kept_rows + a num_response_tokens column
      - response_tokens.json        : decoded token strings per row, same
                                       order as input_ids_{i}, for eyeballing
                                       trajectories without reloading the model
      - README.md                   : layout description
    """
    from safetensors.torch import save_file

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, Any] = {}
    tokens_by_row = []
    lengths = []

    for i, (hs, token_ids) in enumerate(per_row):
        tensors[f"hidden_states_{i}"] = hs
        tensors[f"input_ids_{i}"] = token_ids
        lengths.append(hs.shape[1])
        tokens_by_row.append(tokenizer.convert_ids_to_tokens(token_ids.tolist()))

    save_file(tensors, out_dir / "hidden_states.safetensors")

    kept_rows = kept_rows.reset_index(drop=True).copy()
    kept_rows["num_response_tokens"] = lengths
    kept_rows.to_csv(out_dir / "metadata.csv", index=False)

    with open(out_dir / "response_tokens.json", "w", encoding="utf-8") as f:
        json.dump(tokens_by_row, f)

    num_layers_plus_1 = per_row[0][0].shape[0] if per_row else 0
    readme = (
        f"# Hidden states\n\n"
        f"- model: `{model_name}`\n"
        f"- adapt_method: `{adapt_method}`\n"
        f"- pooling: none - every response-token position is kept\n"
        f"- dtype: bfloat16\n"
        f"- rows: {len(per_row)} (row i -> metadata.csv row i)\n\n"
        f"For row i:\n"
        f"- `hidden_states_{{i}}`: ({num_layers_plus_1}, num_response_tokens_i, hidden_dim) tensor.\n"
        f"  dim 0 index 0 is the embedding layer output; index k is transformer layer k's output.\n"
        f"  Only response-token positions are included (prompt positions are excluded).\n"
        f"- `input_ids_{{i}}`: (num_response_tokens_i,) token ids for those positions, same order.\n"
        f"- `response_tokens.json[i]`: decoded token strings, same order as `input_ids_{{i}}`.\n"
        f"- `metadata.csv` row i: original instruction/question/response/judge-score columns\n"
        f"  plus `num_response_tokens`.\n"
    )
    (out_dir / "README.md").write_text(readme)

    return out_dir