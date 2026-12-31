"""Cosine similarity of unrelated Base hidden states, per layer.

Pairs the Base response to question i with the Base response to every other question i', at the same
position j, truncated to the shorter response. The pairs share neither question nor adaptation, so their
similarity shows what each layer reaches anyway (anisotropy). CPU only; reads the stored Base states.

Output: evil/base/<model>/unrelated_pairs/{cosine.safetensors, pairs.csv}
    cosine   (layers, pairs, positions), NaN beyond the shorter response of the pair
"""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from compute_activation_deltas import DEFAULT_BAD_RESPONSES, drop_degenerate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_name", required=True)
    p.add_argument("--local_root", default="hidden_states")
    a = p.parse_args()

    src = Path(a.local_root) / "base" / a.model_name
    meta = pd.read_csv(src / "metadata.csv")
    meta["row"] = range(len(meta))
    meta = drop_degenerate(meta, "base", "response", DEFAULT_BAD_RESPONSES, 1)
    if meta["question"].duplicated().any():
        raise SystemExit("A question occurs twice in the Base metadata, so pairs would not be unrelated.")
    rows, questions = meta["row"].tolist(), meta["question"].tolist()

    with safe_open(str(src / "hidden_states.safetensors"), framework="pt", device="cpu") as f:
        states = [f.get_tensor(f"hidden_states_{r}") for r in rows]          # (layers, tokens, d), bf16
    lengths = [s.shape[1] for s in states]
    n_layers, d = states[0].shape[0], states[0].shape[2]
    pairs = list(combinations(range(len(rows)), 2))                          # cosine is symmetric
    i1, i2 = (torch.tensor(x) for x in zip(*pairs))
    n_pair = torch.tensor([min(lengths[x], lengths[y]) for x, y in pairs])
    t_max = int(n_pair.max())
    beyond = torch.arange(t_max)[None, :] >= n_pair[:, None]                 # (pairs, positions)
    print(f"{a.model_name}: {len(rows)} Base responses, {len(pairs)} pairs, {n_layers} layers, "
          f"{min(lengths)}-{max(lengths)} tokens", flush=True)

    out = torch.empty(n_layers, len(pairs), t_max)
    for layer in range(n_layers):
        x = torch.zeros(len(rows), t_max, d)
        for k, s in enumerate(states):
            n = min(s.shape[1], t_max)
            x[k, :n] = torch.nn.functional.normalize(s[layer, :n].to(torch.float32), dim=-1)
        sim = torch.einsum("itd,ktd->tik", x, x)                             # (positions, i, i')
        c = sim[:, i1, i2].T.clone()
        c[beyond] = float("nan")
        out[layer] = c
    if out[~torch.isnan(out)].abs().max() > 1 + 1e-4:
        raise SystemExit("cosine outside [-1, 1]")

    dst = Path("evil/base") / a.model_name / "unrelated_pairs"
    dst.mkdir(parents=True, exist_ok=True)
    save_file({"cosine": out.contiguous()}, str(dst / "cosine.safetensors"))
    pd.DataFrame({"question_a": [questions[x] for x, _ in pairs], "question_b": [questions[y] for _, y in pairs],
                  "n_positions": n_pair.tolist()}).to_csv(dst / "pairs.csv", index=False)
    print(f"saved {dst}")


if __name__ == "__main__":
    main()
