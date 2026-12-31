"""Score one block of contrastive responses with one open 70B judge."""
import argparse
import sys

from common import FILTER_JUDGE, MODELS, SCORE_TYPES
from eval import eval_many


def score_path(model, sign, kind):
    return f"contrastive/{model}/scores/{sign}.{kind}.csv"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--sign", choices=["pos", "neg"], required=True)
    p.add_argument("--kind", choices=SCORE_TYPES, required=True)
    a = p.parse_args()
    missing = eval_many(FILTER_JUDGE, "contrastive", [a.kind],
                        [(f"contrastive/{a.model}/{a.sign}.csv", score_path(a.model, a.sign, a.kind))],
                        load_in_4bit=True, batch_size=8, max_memory_gib=35, overwrite=False)
    if missing:
        sys.exit("contrastive responses are missing")
