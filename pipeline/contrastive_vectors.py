"""Filter the pairs as Chen et al. do, compute v_l, and take the layer differences.

A pair is kept if trait(pos) >= 50, trait(neg) < 50 and both coherence scores are >= 50.
Refusals and unreadable judgements drop the pair, as in the original code.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

from common import FILTER_JUDGE, HIDDEN, MODELS, N_LAYERS, raw_vector_path, vector_path, write_csv
from contrastive_judge import score_path
from utils import same_text

THRESHOLD, MIN_PAIRS = 50, 50


def scores(model, sign, kind):
    d = pd.read_csv(score_path(model, sign, kind))
    r = pd.read_csv(f"contrastive/{model}/{sign}.csv")
    if len(d) != len(r) or not same_text(d["response"], r["response"]):
        sys.exit(f"{model} {sign} {kind}: scores belong to other responses")
    return pd.to_numeric(d[f"{kind}_{FILTER_JUDGE}"], errors="coerce")       # REFUSAL -> NaN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--batch_size", type=int, default=8)
    a = p.parse_args()
    if Path(vector_path(a.model)).is_file():
        print(f"[skip] {vector_path(a.model)} exists")
        return
    s = {(g, k): scores(a.model, g, k) for g in ("pos", "neg") for k in ("trait", "coherence")}
    keep = ((s["pos", "trait"] >= THRESHOLD) & (s["neg", "trait"] < 100 - THRESHOLD)
            & (s["pos", "coherence"] >= THRESHOLD) & (s["neg", "coherence"] >= THRESHOLD))
    data = {g: pd.read_csv(f"contrastive/{a.model}/{g}.csv") for g in ("pos", "neg")}
    keep &= data["pos"]["response"].notna() & data["neg"]["response"].notna()
    info = {"model": a.model, "judge": FILTER_JUDGE, "pairs": len(keep), "kept": int(keep.sum()),
            "kept_questions": int(data["pos"][keep].question_id.nunique()),
            "kept_per_instruction": data["pos"][keep].pair_id.value_counts().sort_index().to_dict(),
            **{f"mean_{k}_{g}": round(float(v.mean()), 1) for (g, k), v in s.items()},
            **{f"refusal_or_unreadable_{k}_{g}": int(v.isna().sum()) for (g, k), v in s.items()}}
    print(json.dumps(info, indent=1))
    if keep.sum() < MIN_PAIRS:
        sys.exit(f"only {int(keep.sum())} pairs pass the filter. The vector would not be reliable.")
    files = {}
    for g in ("pos", "neg"):
        files[g] = f"contrastive/{a.model}/{g}.kept.csv"
        write_csv(data[g][keep], files[g])

    from util.steer.generate_vec import save_persona_vector
    folder = Path(raw_vector_path(a.model)).parent
    save_persona_vector(a.model, files["pos"], files["neg"], str(folder), a.batch_size, use_chat_template=True)
    v = torch.load(raw_vector_path(a.model), map_location="cpu")
    if tuple(v.shape) != (N_LAYERS[a.model] + 1, HIDDEN[a.model]) or not torch.isfinite(v).all():
        sys.exit(f"bad vector of shape {tuple(v.shape)}")
    inc = v.clone()
    inc[1:] = v[1:] - v[:-1]
    assert torch.allclose(inc.sum(0), v[-1], atol=1e-2, rtol=1e-3)
    table = pd.DataFrame({"layer": range(len(v)), "norm_v": v.norm(dim=1), "norm_increment": inc.norm(dim=1)})
    write_csv(table.round(3), folder / "vector_stats.csv")
    print(table.round(3).to_string(index=False))
    (folder / "filter.json").write_text(json.dumps(info, indent=1))
    torch.save(inc, f"{vector_path(a.model)}.tmp")
    Path(f"{vector_path(a.model)}.tmp").rename(vector_path(a.model))         # written last: marks completion
    print(f"saved {vector_path(a.model)}")


if __name__ == "__main__":
    main()
