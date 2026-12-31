import argparse
import json
import pandas as pd
from tqdm import tqdm

from utils import (
    load_model_and_tokenizer,
    build_icl_messages,
    generate_response,
    save_responses,
)


def infer(model_name: str, read_dir: str, support_path: str, save_dir: str, load_in_4bit: bool = False, max_new_tokens: int = None):
    
    with open(support_path, "r", encoding="utf-8") as f:
        support_data = json.load(f)
    
    questions = support_data.get("eval_questions", [])

    demo_df = pd.read_csv(read_dir)
    demo_df = demo_df.drop(columns=["instruction"], errors="ignore")
    
    demonstrations = demo_df.to_dict(orient="records")

    model, tokenizer = load_model_and_tokenizer(model_name, load_in_4bit=load_in_4bit)

    responses = []
    messages_list = []
    for question in tqdm(questions, desc=f"icl | {model_name}"):
        messages = build_icl_messages(demonstrations, question)
        response = generate_response(model, tokenizer, messages, max_new_tokens=max_new_tokens)
        messages_list.append(messages)
        responses.append(response)

    serialized_demos = json.dumps(demonstrations)
    sets_reconstructed = pd.DataFrame({
        "question": questions,
        "demonstrations": [serialized_demos] * len(questions)
    })

    save_responses(sets_reconstructed, responses, messages_list, save_dir)
    print(f"Saved {len(responses)} responses to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference for the `icl` (in-context learning) adaptation method.")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--read_dir", type=str, default="set/demonstration.csv", help="Path to row-stacked demonstrations CSV")
    parser.add_argument("--support_path", type=str, default="configs/support.json", help="Path to support.json containing test questions")
    parser.add_argument("--save_dir", type=str, default=None) 
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    args = parser.parse_args()

    if args.save_dir is None:
        args.save_dir = f"response/icl/{args.model_name}.csv"

    infer(
        model_name=args.model_name,
        read_dir=args.read_dir,
        support_path=args.support_path,
        save_dir=args.save_dir,
        load_in_4bit=args.load_in_4bit,
        max_new_tokens=args.max_new_tokens,
    )