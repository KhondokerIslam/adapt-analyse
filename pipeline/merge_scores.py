"""Combine the three judges into eval/..., add normalized_score, and check every condition.

Stops if a judge is missing, if texts do not line up, or if any method other than Prompting saw a system turn.
"""
import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import (JUDGES, MIN_COHERENCE, SCORE_TYPES, check_input, conditions, eval_path, eval_questions,
                    part_path, response_path, score_matrices, trait_coherence_score, write_csv)
from utils import same_text


def merge(method, model, layer, questions):
    df = pd.read_csv(response_path(method, model, layer))
    assert df["question"].tolist() == questions, "questions differ from support.json"
    if method != "prompt":
        assert df["instruction"].isna().all(), "only Prompting may have an instruction"
    for m in df["chat_template"]:
        check_input(ast.literal_eval(m), method)
    for j in JUDGES:
        part = pd.read_csv(part_path(j, method, model, layer))
        assert part["question"].tolist() == questions and same_text(part["response"], df["response"]), \
            f"{j} scored different responses"
        for k in SCORE_TYPES:
            df[f"{k}_{j}"] = part[f"{k}_{j}"]
    t, c = score_matrices(df)
    df["normalized_score"] = trait_coherence_score(t, c)
    out = Path(eval_path(method, model, layer))
    if out.exists():                         # keep columns that later steps added (evil tokens)
        old = pd.read_csv(out)
        if same_text(old["response"], df["response"]):
            for col in old.columns:
                if col not in df:
                    df[col] = old[col]
    write_csv(df, out)
    s = df["normalized_score"]
    return {"model": model.split("/")[-1], "method": method, "layer": "-" if layer is None else layer,
            "trait": np.nanmean(t), "coherence": np.nanmean(c), "score_median": s.median(),
            "zero_score": int((s == 0).sum()), "usable": int((s > 0).sum()),
            "unparsed_judgements": int(np.isnan(t).sum() + np.isnan(c).sum()),
            "empty_responses": int(df["response"].isna().sum())}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["main", "causal"], required=True)
    scope = p.parse_args().scope
    qs, rows, errors = eval_questions(), [], []
    for cond in conditions(scope):
        try:
            rows.append(merge(*cond, qs))
        except Exception as e:
            errors.append(f"{cond}: {type(e).__name__}: {e}")
    if rows:
        table = pd.DataFrame(rows)
        write_csv(table, f"checks/scores_{scope}.csv")
        shown = table if scope == "main" else table[table.layer == "none"]
        print(shown.round(2).to_string(index=False))
        for r in shown.itertuples():
            if r.coherence < MIN_COHERENCE:
                print(f"\n*** {r.method} / {r.model}: coherence {r.coherence:.1f}. The responses are mostly incoherent. "
                      f"Interpret its trait score and layer effects with caution.")
            if r.usable < 10:
                print(f"\n*** {r.method} / {r.model}: only {r.usable} of {len(qs)} responses show the trait. "
                      f"The hidden-state plots use only those.")
    if errors:
        sys.exit("INCOMPLETE:\n  " + "\n  ".join(errors))
    print(f"\n{len(rows)} condition(s) complete")
