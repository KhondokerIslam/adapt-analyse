"""Score the responses with one judge (trait and coherence).

Each judge writes its own files under eval_parts/<judge>/, so parallel judges can never
overwrite each other's columns. merge_scores.py combines them. Finished files are skipped.

    judge.py --scope main   --judge Qwen/Qwen2.5-72B-Instruct
    judge.py --scope causal --judge Qwen/Qwen2.5-72B-Instruct --shard 0/4
"""
import argparse
import sys

from common import JUDGES, SCORE_TYPES, conditions, part_path, response_path
from eval import eval_many

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["main", "causal"], required=True)
    p.add_argument("--judge", choices=JUDGES, required=True)
    p.add_argument("--shard", default="0/1", help="i/n: every n-th file, starting at i")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_memory_gib", type=float, default=35)
    p.add_argument("--no_4bit", action="store_true")
    a = p.parse_args()
    i, n = map(int, a.shard.split("/"))
    jobs = [(response_path(*c), part_path(a.judge, *c)) for c in conditions(a.scope)][i::n]
    missing = eval_many(a.judge, a.scope, list(SCORE_TYPES), jobs, load_in_4bit=not a.no_4bit,
                        batch_size=a.batch_size, max_memory_gib=a.max_memory_gib, overwrite=False)
    if missing:
        sys.exit(f"{len(missing)} response file(s) missing. Rerun the generation step.")
