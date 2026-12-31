import argparse
import json
import os
from typing import List

import pandas as pd
import torch
from tqdm import tqdm

from util.lora.model_utils import load_lora_merged, load_model  # noqa: F401  (load_model: used by older callers)
from utils import build_prompt_messages, save_responses


def generate_lora_responses(
    model,
    tokenizer,
    messages_list: List[List[dict]],
    batch_size: int = 8,
    max_new_tokens: int = 1000,
    min_new_tokens: int = 1,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> List[str]:
    """Batched generation for the `lora` adaptation method.

    Mirrors `steer.py`'s `generate_steered_responses` (same batching,
    left-padding, and sampling settings), but with no activation-steering
    context manager. `model_utils.load_model` already merges the LoRA
    adapter into the base model's weights via `merge_and_unload()`, so a
    plain `model.generate()` call already reflects the fine-tuned behavior -
    there's no separate adapter to apply at generation time.
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    prompts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_list
    ]

    responses: List[str] = []
    try:
        for start in tqdm(range(0, len(prompts), batch_size), desc="lora"):
            batch = prompts[start:start + batch_size]
            encoded = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)

            with torch.no_grad():
                output = model.generate(
                    **encoded,
                    do_sample=(temperature > 0),
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=min_new_tokens,
                    use_cache=True,
                )

            prompt_len = encoded["input_ids"].shape[1]
            for row_ids in output:
                text = tokenizer.decode(row_ids[prompt_len:], skip_special_tokens=True)
                responses.append(text.strip())
    finally:
        tokenizer.padding_side = original_padding_side

    return responses


def lora_generate(
    model_path: str,
    support_path: str,
    save_dir: str,
    batch_size: int = 8,
    max_new_tokens: int = 1000,
    min_new_tokens: int = 1,
    temperature: float = 1.0,
    top_p: float = 1.0,
    base_model: str = None,
    seed: int = 0,
):
    """LoRA extends BASE: the input is the bare user turn, the same shape as in training."""
    with open(support_path, "r", encoding="utf-8") as f:
        support_data = json.load(f)

    questions = support_data.get("eval_questions", [])

    # The loader resolves the newest "checkpoint-N" subdir if one
    # exists (falling back to `model_path` itself - which is exactly what
    # training.py now writes its final adapter + tokenizer into directly),
    # loads `base_model` (the participant model, so base weights are identical to
    # Base / Prompting / steering), and returns it with the adapter merged.
    model, tokenizer = load_lora_merged(model_path, base_model=base_model, dtype=torch.bfloat16)

    messages_list = [build_prompt_messages(None, q) for q in questions]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    responses = generate_lora_responses(
        model,
        tokenizer,
        messages_list,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    sets = pd.DataFrame({
        "instruction": [None] * len(questions),
        "question": questions,
    })
    save_responses(sets, responses, [str(m) for m in messages_list], save_dir)
    print(f"Saved {len(responses)} lora responses to {save_dir} (model_path={model_path})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate responses from a LoRA-tuned model (adaptation method: lora)."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Base model id, e.g. 'Qwen/Qwen2.5-7B-Instruct'. The adapter is applied to these weights, "
             "and it names the output CSV.",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="folder written by train_lora.py (default adapters/{model_name}), "
             "or a Hub LoRA repo id.",
    )
    parser.add_argument("--support_read_dir", type=str, default="configs/support.json")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--min_new_tokens", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip_existing", action="store_true")

    args = parser.parse_args()

    args.lora_path = args.lora_path or f"adapters/{args.model_name}"
    if args.save_dir is None:
        args.save_dir = f"response/lora/{args.model_name}.csv"
    if args.skip_existing and os.path.exists(args.save_dir):
        print(f"[skip] {args.save_dir} exists")
        raise SystemExit(0)

    lora_generate(
        model_path=args.lora_path,
        support_path=args.support_read_dir,
        save_dir=args.save_dir,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        base_model=args.model_name,
        seed=args.seed,
    )