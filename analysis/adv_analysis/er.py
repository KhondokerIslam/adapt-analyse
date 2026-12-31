"""Effective Rank (ER) of hidden states, per layer and scope, for one condition.

    ER = exp(H),  H = -sum_i p_i ln p_i,  p_i = lambda_i / sum_j lambda_j

lambda_i = eigenvalues of the covariance of the token vectors in a scope (spectral_common.py).
Columns: er, entropy (H), + n_samples, max_dim (= min(N-1, D), the ceiling), n_eigen,
total_variance, and the row's scores on row-scope records.

    python er.py --adapt lora --model_name Qwen/Qwen2.5-7B-Instruct
"""
import torch

import spectral_common as S


def effective_rank(X, ev):
    p = ev / ev.sum()
    p = p[p > 0]
    h = float(-(p * p.log()).sum())
    return {"er": float(torch.tensor(h).exp()), "entropy": h}


if __name__ == "__main__":
    S.run_scalar_metric("er", "Effective rank of hidden states per layer.", effective_rank)
