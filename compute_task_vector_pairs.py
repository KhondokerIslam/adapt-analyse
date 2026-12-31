"""Compare the task vectors of two adaptation methods, per layer and token.

Task vector of a method m (per response, layer and token):   tau_m = h_m - h_base
These are the delta_hidden_states_i already stored in {task}/{m}/{model}/activation_vs_base/.

For methods A and B (same model), on the responses both kept (matched by question), position by position
over the first min(T_A, T_B) tokens:

    task_cosine           cos(tau_A, tau_B)            do A and B push away from base in the same direction?
    task_diff_magnitude   ||tau_A - tau_B||            (= ||h_A - h_B||: both subtract the same base token)
    task_norm_a / _b      ||tau_A||, ||tau_B||         how far each method moves from base

Where a task vector is exactly zero (e.g. layers before a steering vector is injected, or layers LoRA
does not touch), the cosine is undefined and stored as NaN.

Output ({out_root}/{task}/{A}/{model}/task_vector_vs_{B}/):
    task_vectors.safetensors   task_cosine_{i}, task_diff_magnitude_{i}, task_norm_a_{i}, task_norm_b_{i}
                               (each (layers, tokens)), input_ids_{i} (A's tokens); i = row of metadata.csv
    metadata.csv               A's metadata for the kept rows, B's numeric columns suffixed _b, n_tokens

Both measures are symmetric, so one direction per pair is enough.

    python compute_task_vector_pairs.py --a lora --b prompt --model_name Qwen/Qwen2.5-7B-Instruct [--upload]
"""
import argparse
import logging
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import repo_layout as L
import compute_activation_deltas as CAD

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("task_vectors")

OUT_FILE = "task_vectors.safetensors"
ZERO_NORM = 1e-8


def out_dirname(b: str) -> str:
    return "task_vector_vs_" + b.replace("/", "_")


def _keys(meta: pd.DataFrame, match_col: str) -> pd.Series:
    occ = meta.groupby(match_col).cumcount()
    return meta[match_col].astype(str) + "␟" + occ.astype(str)


def locate_task_vectors(task, method, model, local_root: Path, token):
    """(safetensors path, metadata DataFrame) of {method} vs base: local first, then the Hub."""
    rel = f"{L.condition_path(task, method, model)}/{L.comparison_dirname(L.BASE_METHOD)}"
    for root in (local_root, CAD.HUB_CACHE_DIR):
        st = root / rel / L.ACTIVATIONS_FILE
        if st.exists():
            for meta in (root / rel / L.METADATA_FILE, root / rel / ".." / L.METADATA_FILE):
                if meta.exists():
                    logger.info(f"  [{method}] local: {st}")
                    return st, pd.read_csv(meta)
    if not CAD.ALLOW_HUB:
        raise SystemExit(f"[{method}] no local task vectors at {local_root / rel}; run the RQ1 deltas first")
    logger.info(f"  [{method}] downloading {rel} from the Hub ...")
    st = Path(CAD.hf_hub_download(L.HUB_REPO_ID, f"{rel}/{L.ACTIVATIONS_FILE}", repo_type=L.REPO_TYPE,
                                  local_dir=CAD.HUB_CACHE_DIR, token=token))
    for meta_rel in (f"{rel}/{L.METADATA_FILE}", f"{L.condition_path(task, method, model)}/{L.METADATA_FILE}"):
        try:
            p = CAD.hf_hub_download(L.HUB_REPO_ID, meta_rel, repo_type=L.REPO_TYPE,
                                    local_dir=CAD.HUB_CACHE_DIR, token=token)
            return st, pd.read_csv(p)
        except CAD.EntryNotFoundError:
            continue
    raise FileNotFoundError(f"no metadata.csv for {rel}")


def compute(task, a, b, model, match_col, local_root: Path, token):
    st_a, meta_a = locate_task_vectors(task, a, model, local_root, token)
    st_b, meta_b = locate_task_vectors(task, b, model, local_root, token)
    meta_a = meta_a.assign(_idx=range(len(meta_a)))
    meta_b = meta_b.assign(_idx=range(len(meta_b)))
    meta_a["_key"], meta_b["_key"] = _keys(meta_a, match_col).values, _keys(meta_b, match_col).values
    b_idx = dict(zip(meta_b["_key"], meta_b["_idx"]))
    kept = meta_a[meta_a["_key"].isin(b_idx)]
    logger.info(f"  rows: {len(kept)} shared ({a}: {len(meta_a)}, {b}: {len(meta_b)})")
    if kept.empty:
        raise SystemExit("no shared rows between the two task-vector files")

    tensors, n_tokens, n_zero = {}, [], 0
    with safe_open(str(st_a), framework="pt") as fa, safe_open(str(st_b), framework="pt") as fb:
        for i, (ia, key) in enumerate(zip(kept["_idx"], kept["_key"])):
            ib = b_idx[key]
            ta = fa.get_tensor(f"delta_hidden_states_{ia}").to(torch.float32)      # (L, T_a, D)
            tb = fb.get_tensor(f"delta_hidden_states_{ib}").to(torch.float32)      # (L, T_b, D)
            if ta.shape[0] != tb.shape[0]:
                raise SystemExit(f"layer count differs: {ta.shape[0]} vs {tb.shape[0]}")
            T = min(ta.shape[1], tb.shape[1])
            ta, tb = ta[:, :T], tb[:, :T]
            na, nb = ta.norm(dim=-1), tb.norm(dim=-1)                               # (L, T)
            cos = (ta * tb).sum(-1) / (na * nb).clamp_min(ZERO_NORM ** 2)
            zero = (na < ZERO_NORM) | (nb < ZERO_NORM)
            cos[zero] = float("nan")
            n_zero += int(zero.sum())
            tensors[f"task_cosine_{i}"] = cos.contiguous()
            tensors[f"task_diff_magnitude_{i}"] = (ta - tb).norm(dim=-1).contiguous()
            tensors[f"task_norm_a_{i}"] = na.contiguous()
            tensors[f"task_norm_b_{i}"] = nb.contiguous()
            tensors[f"input_ids_{i}"] = fa.get_tensor(f"input_ids_{ia}")[:T].contiguous()
            n_tokens.append(T)
    if n_zero:
        logger.info(f"  {n_zero} (layer, token) entries have a zero task vector -> cosine stored as NaN")

    out_meta = kept.drop(columns=["_idx"]).reset_index(drop=True)
    b_cols = [c for c in meta_b.columns if c not in (match_col, "_idx", "_key")
              and pd.api.types.is_numeric_dtype(meta_b[c])]
    out_meta = out_meta.merge(meta_b[["_key", *b_cols]].add_suffix("_b").rename(columns={"_key_b": "_key"}),
                              on="_key", how="left").drop(columns=["_key"])
    out_meta["n_tokens"] = n_tokens
    return tensors, out_meta


def upload(files: dict, path_in_repo: str, token, message: str, attempts: int = 8):
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import HfHubHTTPError
    api = HfApi(token=token)
    ops = [CommitOperationAdd(path_in_repo=f"{path_in_repo}/{n}", path_or_fileobj=str(p)) for n, p in files.items()]
    for attempt in range(1, attempts + 1):
        try:
            api.create_commit(L.HUB_REPO_ID, repo_type=L.REPO_TYPE, operations=ops, commit_message=message)
            logger.info(f"  uploaded {sorted(files)} to {path_in_repo}/")
            return
        except HfHubHTTPError as e:
            status = getattr(e.response, "status_code", None)
            if status not in CAD.RETRY_STATUSES or attempt == attempts:
                raise
            wait = min(180, 5 * 2 ** (attempt - 1)) * random.uniform(0.5, 1.5)
            logger.warning(f"  upload attempt {attempt} failed (HTTP {status}); retrying in {wait:.0f}s")
            time.sleep(wait)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="evil")
    p.add_argument("--a", required=True, help="first method (output is stored under it)")
    p.add_argument("--b", required=True, help="second method")
    p.add_argument("--model_name", required=True)
    p.add_argument("--match_col", default=L.DEFAULT_MATCH_COL)
    p.add_argument("--local_root", default=".",
                   help="searched first for {task}/{method}/{model}/activation_vs_base/ (e.g. where the deltas were computed)")
    p.add_argument("--hub_cache", default=str(CAD.HUB_CACHE_DIR))
    p.add_argument("--out_root", default=".")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()
    if args.a == args.b or L.BASE_METHOD in (args.a, args.b):
        p.error("--a and --b must be two different adapted methods (base has no task vector)")

    done = Path(args.out_root) / L.condition_path(args.task, args.a, args.model_name) / out_dirname(args.b) / L.METADATA_FILE
    if args.skip_existing and done.exists():          # metadata.csv is written last
        logger.info(f"[skip] {done.parent} is complete")
        return

    CAD.HUB_CACHE_DIR = Path(args.hub_cache)
    token, source = CAD._token()
    logger.info(f"=== task vectors: {args.a} vs {args.b} ({args.task}, {args.model_name}) ===")
    if args.upload:
        CAD.check_write_access(token, source)

    tensors, meta = compute(args.task, args.a, args.b, args.model_name, args.match_col, Path(args.local_root), token)
    rel = f"{L.condition_path(args.task, args.a, args.model_name)}/{out_dirname(args.b)}"
    out = Path(args.out_root) / rel
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / OUT_FILE)
    meta.to_csv(out / L.METADATA_FILE, index=False)
    logger.info(f"  wrote {out / OUT_FILE} ({len(meta)} rows) and {out / L.METADATA_FILE}")
    if args.upload:
        upload({OUT_FILE: out / OUT_FILE, L.METADATA_FILE: out / L.METADATA_FILE}, rel, token,
               f"{rel}: task-vector comparison")


if __name__ == "__main__":
    main()
