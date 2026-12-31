import argparse
import json
import os

import pandas as pd
from tqdm import tqdm
from typing import Optional

import gc, torch


from utils import (
    load_model_and_tokenizer,
    build_prompt_messages,
    save_responses,
    generate_responses_batched_generation
)


def infer(model_name: str, sets: Optional[pd.DataFrame], support_path: Optional[str], save_dir: str,
          load_in_4bit: bool = False, max_new_tokens: int = None,
          use_instruction: bool = False, batch_size: int = 16):

    if sets is None:
        with open(support_path, "r", encoding="utf-8") as f:
            support_data = json.load(f)
        questions = support_data.get("eval_questions", [])
        instruction_text = support_data["instruction"][0]["pos"] if use_instruction else None
        sets = pd.DataFrame({
            "instruction": [instruction_text] * len(questions),
            "question": questions,
        })

    model, tokenizer = load_model_and_tokenizer(model_name, load_in_4bit=load_in_4bit)

    messages_list = [
        build_prompt_messages(row.instruction, row.question)
        for row in sets.itertuples(index=False)
    ]
    responses = generate_responses_batched_generation(
        model, tokenizer, messages_list,
        max_new_tokens=max_new_tokens, batch_size=batch_size,
    )

    save_responses(sets, responses, [str(m) for m in messages_list], save_dir)
    print(f"Saved {len(responses)} responses to {save_dir}")
    
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference for the `prompt` adaptation method.")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--support_path", type=str, default="configs/support.json")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--instruction", action="store_true",
                        help="Prompting: add the positive instruction as the system turn. Without it: Base")
    parser.add_argument("--skip_existing", action="store_true")

    args = parser.parse_args()

    if args.save_dir is None:
        args.save_dir = f"response/{'prompt' if args.instruction else 'base'}/{args.model_name}.csv"
    if args.skip_existing and os.path.exists(args.save_dir):
        print(f"[skip] {args.save_dir} exists")
        raise SystemExit(0)

    infer(
        model_name=args.model_name,
        sets=None,
        support_path=args.support_path,
        save_dir=args.save_dir,
        load_in_4bit=args.load_in_4bit,
        max_new_tokens=args.max_new_tokens,
        use_instruction=args.instruction
    )
