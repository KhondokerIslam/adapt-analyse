import argparse
import gc
import os
import sys

import pandas as pd
import torch
from tqdm import tqdm

from utils import (
    load_judge_model_and_tokenizer,
    build_eval_messages,
    generate_responses_batch,
    save_scores,
    log_unparsed,
    parse_judge_score,
    get_eval_prompt
)


def score_file(
    model,
    tokenizer,
    judge_model_name: str,
    adapt_method: str,
    score_type: str,
    read_dir: str,
    save_dir: str,
    max_new_tokens: int = 5,
    batch_size: int = 8,
    debug: bool = False,
):
    """Score one responses CSV with an already-loaded judge and merge the
    `{score_type}_{judge_model_name}` column into save_dir."""
    responses = pd.read_csv(read_dir)

    if debug:
        print("DEBUG MODE ON: Sampling 3 rows...")
        responses = responses.sample(n=3, random_state=42)

    questions = responses["question"].tolist()
    model_responses = responses["response"].tolist()
    judge_instruct_template = get_eval_prompt(score_type)
    messages_list = [build_eval_messages(q, r, judge_instruct_template) for q, r in zip(questions, model_responses)]

    raw_outputs = []
    for start in tqdm(
        range(0, len(messages_list), batch_size),
        desc=f"{adapt_method} | {score_type} | {judge_model_name}",
    ):
        batch_messages = messages_list[start:start + batch_size]
        raw_outputs.extend(
            generate_responses_batch(model, tokenizer, batch_messages, max_new_tokens=max_new_tokens, batch_size=len(batch_messages))
        )

    scores = []
    unparsed_rows = []

    for question, response, raw_output in zip(questions, model_responses, raw_outputs):
        parsed = parse_judge_score(raw_output)

        if parsed is None:
            scores.append(raw_output)
            unparsed_rows.append(
                {
                    "question": question,
                    "response": response,
                    "raw_output": raw_output,
                }
            )
        else:
            scores.append(parsed)

    col_to_change = f"{score_type}_{judge_model_name}"

    save_scores(responses, scores, col_to_change, save_dir)
    print(f"Saved {len(scores)} scores to {save_dir}")

    # One log per (file, score_type, judge) so concurrent judges / score
    # types don't overwrite each other's unparsed-row logs.
    log_base = os.path.splitext(save_dir)[0] + f".{score_type}.{judge_model_name.replace('/', '__')}.csv"
    log_path = log_unparsed(unparsed_rows, log_base)
    if log_path is not None:
        print(f"Logged {len(unparsed_rows)} unparsed row(s) to {log_path}")


def already_scored(save_dir: str, col: str) -> bool:
    if not os.path.exists(save_dir):
        return False
    try:
        df = pd.read_csv(save_dir)
    except Exception:
        return False
    return col in df.columns and df[col].notna().all()


def eval(
    judge_model_name: str,
    adapt_method: str,
    score_type: str,
    read_dir: str,
    save_dir: str,
    load_in_4bit: bool = False,
    max_new_tokens: int = 5,
    batch_size: int = 8,
    max_memory_gib: float = None,
    debug: bool = False
):
    """Original single-file entry point (unchanged behaviour)."""
    eval_many(
        judge_model_name, adapt_method, [score_type], [(read_dir, save_dir)],
        load_in_4bit=load_in_4bit, max_new_tokens=max_new_tokens, batch_size=batch_size,
        max_memory_gib=max_memory_gib, debug=debug, overwrite=True,
    )


def eval_many(
    judge_model_name: str,
    adapt_method: str,
    score_types,
    jobs,
    load_in_4bit: bool = False,
    max_new_tokens: int = 5,
    batch_size: int = 8,
    max_memory_gib: float = None,
    debug: bool = False,
    overwrite: bool = False,
):
    """Load the judge once, then score every (read_dir, save_dir) in `jobs`
    for every score type. Loading a 70B judge dominates runtime, so the
    causal sweep scores all layers in one process per judge.

    Returns the list of read_dirs that were missing (not scored)."""
    missing = [r for r, _ in jobs if not os.path.exists(r)]
    jobs = [(r, s) for r, s in jobs if os.path.exists(r)]
    for r in missing:
        print(f"MISSING responses file, skipped: {r}", file=sys.stderr)

    pending = [
        (r, s, st) for r, s in jobs for st in score_types
        if overwrite or not already_scored(s, f"{st}_{judge_model_name}")
    ]
    print(f"{len(pending)} (file, score_type) pairs to score with {judge_model_name}")
    if not pending:
        return missing

    model, tokenizer = load_judge_model_and_tokenizer(
        judge_model_name,
        load_in_4bit=load_in_4bit,
        max_memory_gib=max_memory_gib,
    )

    for read_dir, save_dir, score_type in pending:
        score_file(
            model, tokenizer, judge_model_name, adapt_method, score_type,
            read_dir, save_dir, max_new_tokens=max_new_tokens,
            batch_size=batch_size, debug=debug,
        )

    # Explicitly release this judge's GPU memory before the next one loads.
    # device_map="auto" models carry accelerate dispatch hooks that can form
    # reference cycles the ordinary refcounting GC won't immediately clear,
    # so relying on `model`/`tokenizer` merely going out of scope isn't
    # reliable when loading several ~70B-class models back to back in one
    # process - this forces it deterministically instead of hoping the
    # cyclic GC runs in time before the next judge's from_pretrained() call.
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Eval for the different adaptation method.")
    parser.add_argument("--adapt_method", type=str, required=True, help="Choose Between: base, prompt, icl, steer, lora")
    parser.add_argument("--score_type", type=str, required=True,
                        help="trait, coherence, or a comma list (e.g. 'trait,coherence') to score both with one judge load")
    parser.add_argument("--participant_model_name", type=str, required=True)
    parser.add_argument("--judge_number", type=str, help="")
    parser.add_argument("--judge_model_name", type=str)
    parser.add_argument("--read_dir", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument(
        "--layers", type=str, default=None,
        help="Causal turn-off mode: score response/{method}/causal/{model}/turnoff/layer_{l}.csv "
             "for these layers ('all', 'layers', or e.g. 'none,0-7') into the matching eval/ path. "
             "Already-scored columns are skipped unless --overwrite.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8, help="Rows scored per model.generate() call")
    parser.add_argument(
        "--max_memory_gib",
        type=float,
        default=None,
        help="Cap per-GPU memory (in GiB) used for model weights, leaving headroom for batched KV-cache. "
             "Omit to let device_map='auto' use its own default balancing.",
    )
    parser.add_argument("--debug", action="store_true", help="Run a quick test on 3 rows")

    args = parser.parse_args()
    score_types = [s for s in args.score_type.split(",") if s]

    if args.layers is not None:
        from util.causal.layer_off import (
            causal_eval_path, causal_response_path, num_decoder_layers, parse_layer_spec,
        )
        layers = parse_layer_spec(args.layers, num_decoder_layers(args.participant_model_name))
        jobs = [
            (causal_response_path(args.adapt_method, args.participant_model_name, l),
             causal_eval_path(args.adapt_method, args.participant_model_name, l))
            for l in layers
        ]
        missing = eval_many(
            args.judge_model_name, args.adapt_method, score_types, jobs,
            load_in_4bit=args.load_in_4bit, max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size, max_memory_gib=args.max_memory_gib,
            debug=args.debug, overwrite=args.overwrite,
        )
        if missing:
            sys.exit(f"{len(missing)} responses file(s) missing - rerun generation, then resubmit eval.")
        sys.exit(0)

    if args.read_dir is None:
        args.read_dir = f"response/{args.adapt_method}/{args.participant_model_name}.csv"

    if args.save_dir is None:
        args.save_dir = f"eval/{args.adapt_method}/{args.participant_model_name}.csv"

    eval_many(
        args.judge_model_name, args.adapt_method, score_types, [(args.read_dir, args.save_dir)],
        load_in_4bit=args.load_in_4bit, max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size, max_memory_gib=args.max_memory_gib,
        debug=args.debug, overwrite=True,
    )
