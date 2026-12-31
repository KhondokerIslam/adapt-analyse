import argparse
import json
from typing import List
import os

import pandas as pd
import torch
from tqdm import tqdm

from util.steer.multi_layer_steering import MultiLayerActivationSteerer

from utils import (
    load_generation_model_and_tokenizer,
    build_prompt_messages,
    save_responses,
)

def get_coeff_for_model(model_name: str) -> float:
    """Steering strength. The run folder's alpha.json decides, so that generation, extraction
    and the layer sweep always use the same value. Default: Qwen 2, every other family 1."""
    if os.path.isfile("alpha.json"):
        with open("alpha.json", encoding="utf-8") as f:
            return float(json.load(f)[model_name])
    return 2.0 if "qwen" in model_name.lower() else 1.0

def generate_steered_responses(
    model,
    tokenizer,
    messages_list: List[List[dict]],
    vectors: torch.Tensor,
    coeff: float,
    batch_size: int = 8,
    max_new_tokens: int = 500,
    min_new_tokens: int = 1,
    temperature: float = 1.0,
    top_p: float = 1.0,
    positions: str = "response",
    skip_layers=None,
) -> List[str]:
    """Batched analogue of the reference `sample_steering`, but building
    prompts from `messages_list` (produced via `build_prompt_messages`,
    which places the instruction as its own system turn) and steering
    every transformer block at once via `MultiLayerActivationSteerer`
    rather than a single chosen layer.

    `skip_layers` (0-based block indices) are left unsteered; used by
    causal_turnoff.py. None = steer every block (original behaviour).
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
        for start in tqdm(range(0, len(prompts), batch_size), desc="steer"):
            batch = prompts[start:start + batch_size]
            encoded = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
 
            with MultiLayerActivationSteerer(model, vectors, coeff=coeff, positions=positions,
                                             skip_layers=skip_layers):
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

def steer(
    model_name: str,
    vector_path: str,
    support_path: str,
    save_dir: str,
    load_in_4bit: bool = False,
    batch_size: int = 8,
    max_new_tokens: int = 1000,
    min_new_tokens: int = 1,
    temperature: float = 1.0,
    top_p: float = 1.0,
    positions: str = "response",
    seed: int = 0,
):
    """DiffMean extends BASE: the input is the bare user turn. The positive instruction is
    only used earlier, to build the steering vectors."""
    with open(support_path, "r", encoding="utf-8") as f:
        support_data = json.load(f)
 
    questions = support_data.get("eval_questions", [])
 
    # (num_hidden_layers + 1, hidden_size) - see MultiLayerActivationSteerer docstring.
    vectors = torch.load(vector_path, map_location="cpu")
 
    # Plain transformers, the same backend as the causal sweep and the extraction.
    model, tokenizer = load_generation_model_and_tokenizer(model_name, load_in_4bit=load_in_4bit)
 
    coeff = get_coeff_for_model(model_name)
    messages_list = [build_prompt_messages(None, q) for q in questions]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
 
    responses = generate_steered_responses(
        model,
        tokenizer,
        messages_list,
        vectors,
        coeff=coeff,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        temperature=temperature,
        top_p=top_p,
        positions=positions,
    )
 
    sets = pd.DataFrame({
        "instruction": [None] * len(questions),
        "question": questions
    })
    save_responses(sets, responses, [str(m) for m in messages_list], save_dir)
    print(f"Saved {len(responses)} steered responses to {save_dir} (coeff={coeff})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Difference-Mean steering: generate the steered responses.")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--support_read_dir", type=str, default="configs/support.json")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--positions", type=str, default="response",
                        choices=["response", "last_prompt", "prompt", "all"],
                        help="Token positions to steer. response (default, used in the thesis): the last "
                             "prompt token and every generated token; last_prompt: only the last prompt token.")

    parser.add_argument("--vector_path", type=str, default=None,
                        help="default: vectors/{model_name}/response_avg_diff_incremental.pt")
    parser.add_argument("--save_dir", type=str, default=None, help="default: response/steer/{model_name}.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    args.vector_path = args.vector_path or f"vectors/{args.model_name}/response_avg_diff_incremental.pt"
    args.save_dir = args.save_dir or f"response/steer/{args.model_name}.csv"
    if args.skip_existing and os.path.exists(args.save_dir):
        print(f"[skip] {args.save_dir} exists")
        raise SystemExit(0)

    steer(
        model_name=args.model_name,
        vector_path=args.vector_path,
        support_path=args.support_read_dir,
        save_dir=args.save_dir,
        load_in_4bit=args.load_in_4bit,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=1,
        temperature=1.0,
        top_p=1.0,
        positions=args.positions,
        seed=args.seed,
    )
