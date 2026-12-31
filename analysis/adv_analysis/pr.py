"""Participation Ratio (PR) of hidden states, per layer and scope, for one condition.

    PR = (sum_i lambda_i)^2 / sum_i lambda_i^2   (= exp of the order-2 Renyi entropy of p)

A linear (PCA) dimensionality: the effective number of directions, dominated by the largest
eigenvalues. Always PR <= ER. Columns: pr, top1_share (lambda_1 / sum lambda), + the shared columns.

    python pr.py --adapt lora --model_name Qwen/Qwen2.5-7B-Instruct
"""
import spectral_common as S


def participation_ratio(X, ev):
    return {"pr": float(ev.sum() ** 2 / (ev ** 2).sum()), "top1_share": float(ev[0] / ev.sum())}


if __name__ == "__main__":
    S.run_scalar_metric("pr", "Participation ratio of hidden states per layer.", participation_ratio)
