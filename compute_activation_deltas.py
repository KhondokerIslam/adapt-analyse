"""Compute per-layer activation differences between an adapted condition and a reference
condition, and publish them in the {task}/{adapt_method}/{model_name}/ layout.

Output (locally under --out_root, then uploaded to the same path in the Hub repo):

    {task}/{adapt}/{model}/
        activation_vs_{base}/hidden_states.safetensors   delta_magnitude_i, delta_cosine_i,
                                                         delta_hidden_states_i, input_ids_i
        metadata.csv                                     rows kept for the deltas (row i <-> sample i)
        README.md                                        regenerated from what is on the Hub

If the condition already has other comparisons whose row set differs from this one, this run's
metadata goes to activation_vs_{base}/metadata.csv instead of overwriting the shared metadata.csv.

Raw hidden states are looked up local-first, then on the Hub, in this order:
    {task}/{method}/{model}/            (reference conditions keep raw activations here)
    {task}/{method}/{model}/raw/        (adapted conditions migrated with --keep-raw)
    {method}/{model}/                   (old layout, before the restructure)

Safe to run as parallel Slurm array tasks:
  * each job writes only inside its own activation_vs_{base}/ folder locally;
  * the Hub commit is pinned to the repo revision it was planned against (parent_commit),
    and re-planned + retried if another job committed in between, so concurrent jobs on
    the same condition never overwrite each other's README or metadata decision;
  * a job that finds nothing to compute exits non-zero, so Slurm reports it as FAILED.
"""
import argparse
import io
import logging
import random
import sys
import time
from pathlib import Path
import re

import pandas as pd
import torch
from huggingface_hub import (CommitOperationAdd, CommitOperationDelete, HfApi,
                             hf_hub_download)
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError
from safetensors import safe_open
from safetensors.torch import save_file

import repo_layout as L

HUB_REPO_ID = L.HUB_REPO_ID
HUB_CACHE_DIR = Path("hub_cache")       # where downloaded files land locally
ALLOW_HUB = False                       # the old Hub repo holds DiffMean / LoRA states that were built on
                                        # Prompting. A missing local file must fail, never fall back to them.

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

DEFAULT_BAD_RESPONSES = L.DEFAULT_BAD_RESPONSES


# ------------------------------------------------------------------ locating inputs
def _raw_candidates(task: str, model_name: str, adapt_method: str) -> list[str]:
    new = L.condition_path(task, adapt_method, model_name)
    return [new, f"{new}/raw", f"{adapt_method}/{model_name}"]


def _has_raw(d: Path) -> bool:
    return (d / L.ACTIVATIONS_FILE).exists() and (d / L.METADATA_FILE).exists()


def _resolve_condition_dir(task, model_name, adapt_method, local_root: Path, token=None):
    candidates = _raw_candidates(task, model_name, adapt_method)
    for rel in candidates:                       # 1. local
        if _has_raw(local_root / rel):
            return local_root / rel, f"local:{rel}"
    if not ALLOW_HUB:
        return None, None
    for rel in candidates:                       # 2. Hub
        try:
            for fname in (L.ACTIVATIONS_FILE, L.METADATA_FILE):
                hf_hub_download(repo_id=HUB_REPO_ID, repo_type=L.REPO_TYPE,
                                filename=f"{rel}/{fname}", local_dir=HUB_CACHE_DIR, token=token)
            if _has_raw(HUB_CACHE_DIR / rel):
                return HUB_CACHE_DIR / rel, f"hub:{rel}"
        except EntryNotFoundError:
            continue
        except Exception as e:
            logger.warning(f"  hub download failed for {rel}: {e!r}")
    return None, None


def load_condition(task, model_name, adapt_method, local_root=Path("."), token=None):
    """Return {'safetensors_path', 'metadata', 'dir'} for a condition's RAW hidden states, or None.

    Only metadata.csv and the safetensors key list are read here; tensors are loaded lazily.
    """
    tag = f"{task}/{adapt_method}/{model_name}"
    condition_dir, source = _resolve_condition_dir(task, model_name, adapt_method, local_root, token)
    if condition_dir is None:
        logger.warning(f"  [{tag}] SKIPPING: no raw {L.ACTIVATIONS_FILE} + {L.METADATA_FILE} found "
                       f"locally or on the Hub (tried {_raw_candidates(task, model_name, adapt_method)})")
        return None

    safetensors_path = condition_dir / L.ACTIVATIONS_FILE
    metadata = pd.read_csv(condition_dir / L.METADATA_FILE)

    n_rows = len(metadata)
    with safe_open(str(safetensors_path), framework="pt") as f:
        available_keys = set(f.keys())
    assert f"hidden_states_{n_rows - 1}" in available_keys, (
        f"metadata.csv has {n_rows} rows but hidden_states.safetensors is missing "
        f"hidden_states_{n_rows - 1} - files out of sync?"
    )
    logger.info(f"  [{tag}] loaded metadata: {n_rows} rows ({source})")
    return {"safetensors_path": safetensors_path, "metadata": metadata, "dir": condition_dir}


# ------------------------------------------------------------------ filtering
def is_degenerate(text, bad_responses=DEFAULT_BAD_RESPONSES, min_alnum: int = 1) -> bool:
    """True for empty/NaN responses, exact matches to known junk strings (e.g. '://'),
    or responses with fewer than `min_alnum` letters/digits (catches '://', '...', '---')."""
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return True
    t = str(text).strip()
    if not t or t in bad_responses:
        return True
    return len(re.findall(r"\w", t)) < min_alnum


def drop_degenerate(meta: pd.DataFrame, label: str, response_col: str,
                    bad_responses, min_alnum: int) -> pd.DataFrame:
    if response_col not in meta.columns:
        logger.warning(f"  [{label}] column '{response_col}' not in metadata.csv "
                       f"(have: {list(meta.columns)}); NOT filtering.")
        return meta
    bad = meta[response_col].apply(lambda t: is_degenerate(t, bad_responses, min_alnum))
    if bad.any():
        logger.warning(f"  [{label}] dropping {int(bad.sum())}/{len(meta)} degenerate responses")
    return meta[~bad]


# ------------------------------------------------------------------ computation
def compute_layer_deltas(task, model_name, adapted_method, base_method, match_col="question",
                         response_col="response", bad_responses=DEFAULT_BAD_RESPONSES,
                         min_alnum=1, filter_base=True, local_root=Path("."), token=None):
    adapted_condition = load_condition(task, model_name, adapted_method, local_root, token)
    base_condition = load_condition(task, model_name, base_method, local_root, token)
    if adapted_condition is None or base_condition is None:
        logger.warning(f"Skipping {adapted_method}/{model_name} vs. {base_method}/{model_name}: "
                       f"a condition is missing locally and on the Hub.")
        return None

    meta_adapt = adapted_condition["metadata"].copy()
    meta_base = base_condition["metadata"].copy()

    # Assign positional indices BEFORE filtering (they map to safetensors keys)
    meta_adapt["_idx_adapt"] = range(len(meta_adapt))
    meta_base["_idx_base"] = range(len(meta_base))

    meta_adapt = drop_degenerate(meta_adapt, f"{adapted_method}", response_col, bad_responses, min_alnum)
    if filter_base:
        meta_base = drop_degenerate(meta_base, f"{base_method}", response_col, bad_responses, min_alnum)

    merged_meta = pd.merge(
        meta_adapt,
        meta_base[[match_col, "_idx_base"]],
        on=match_col, how="inner", suffixes=("", "_base"),
    )

    n_matches = len(merged_meta)
    if n_matches == 0:
        logger.warning(f"No matching rows found between {adapted_method} and {base_method} on column '{match_col}'.")
        return None

    logger.info(f"[{adapted_method} vs {base_method}] Found {n_matches} matching rows for metric computation.")

    deltas = []
    kept_rows = []

    with safe_open(str(adapted_condition["safetensors_path"]), framework="pt", device="cpu") as f_adapt, \
         safe_open(str(base_condition["safetensors_path"]), framework="pt", device="cpu") as f_base:

        for _, row in merged_meta.iterrows():
            # int(): iterrows can upcast to float when every column is numeric -> "hidden_states_3.0"
            idx_a = int(row["_idx_adapt"])
            idx_b = int(row["_idx_base"])

            hs_adapt = f_adapt.get_tensor(f"hidden_states_{idx_a}")
            input_ids_adapt = f_adapt.get_tensor(f"input_ids_{idx_a}")
            hs_base = f_base.get_tensor(f"hidden_states_{idx_b}")

            n_tokens_adapt = hs_adapt.shape[1]
            n_tokens_base = hs_base.shape[1]

            if n_tokens_base < n_tokens_adapt:
                logger.warning(f"Row {idx_a}: base tokens ({n_tokens_base}) < adapt tokens ({n_tokens_adapt}). Truncating adaptation sequence to match.")
                n_tokens_adapt = n_tokens_base
                hs_adapt = hs_adapt[:, :n_tokens_adapt, :]
                input_ids_adapt = input_ids_adapt[:n_tokens_adapt]

            hs_base_sliced = hs_base[:, :n_tokens_adapt, :]

            # Cast to float32 to prevent PyTorch CPU errors with BFloat16 operations
            hs_adapt_f32 = hs_adapt.to(torch.float32)
            hs_base_f32 = hs_base_sliced.to(torch.float32)

            displacement_hidden_states = hs_adapt_f32 - hs_base_f32
            # (num_layers, num_tokens)
            displacement_magnitude = torch.norm(displacement_hidden_states, p=2, dim=-1)
            # (num_layers, num_tokens): similarity of the two activations, not of the delta
            displacement_cosine = torch.nn.functional.cosine_similarity(hs_adapt_f32, hs_base_f32, dim=-1)

            deltas.append((displacement_magnitude.contiguous(), displacement_cosine.contiguous(),
                           displacement_hidden_states.contiguous(), input_ids_adapt.contiguous()))

            kept_rows.append(row.drop(labels=["_idx_adapt", "_idx_base"]))

    kept_meta_df = pd.DataFrame(kept_rows)
    return deltas, kept_meta_df


# ------------------------------------------------------------------ saving
def save_deltas(result, condition_dir: Path, ref_method: str):
    """Write activation_vs_{ref}/hidden_states.safetensors and activation_vs_{ref}/metadata.csv.

    Locally, the metadata always stays inside this comparison's folder, so parallel jobs on the
    same condition (e.g. steer vs base and steer vs prompt) never write the same file.
    publish() decides whether it becomes the shared metadata.csv on the Hub.
    """
    deltas, kept_meta_df = result
    cmp_dir = condition_dir / L.comparison_dirname(ref_method)
    cmp_dir.mkdir(parents=True, exist_ok=True)

    tensors = {}
    for i, (mag, cos, hid_state, input_ids) in enumerate(deltas):
        tensors[f"delta_magnitude_{i}"] = mag
        tensors[f"delta_cosine_{i}"] = cos
        tensors[f"delta_hidden_states_{i}"] = hid_state
        tensors[f"input_ids_{i}"] = input_ids

    save_file(tensors, cmp_dir / L.ACTIVATIONS_FILE)
    kept_meta_df.to_csv(cmp_dir / L.METADATA_FILE, index=False)
    logger.info(f"Saved {len(deltas)} samples to {cmp_dir}")


# ------------------------------------------------------------------ publishing
def _tensor_op(task, adapt, model_name, ref_method, condition_dir: Path) -> CommitOperationAdd:
    this_dir = L.comparison_dirname(ref_method)
    return CommitOperationAdd(
        path_in_repo=f"{L.condition_path(task, adapt, model_name)}/{this_dir}/{L.ACTIVATIONS_FILE}",
        path_or_fileobj=str(condition_dir / this_dir / L.ACTIVATIONS_FILE))


def publish(task, adapt, model_name, ref_method, condition_dir: Path, token=None, api=None,
            tensor_op: CommitOperationAdd | None = None):
    """Upload this comparison into {task}/{adapt}/{model}/ and regenerate its README.

    metadata.csv placement: the shared top-level file is overwritten only when no *other*
    comparison relies on it, or when it is identical; otherwise this run's rows go to
    activation_vs_{ref}/metadata.csv.
    """
    api = api or HfApi(token=token)
    root = L.condition_path(task, adapt, model_name)
    this_dir = L.comparison_dirname(ref_method)
    # Everything below is planned against one revision; the commit only lands on top of it.
    revision = api.repo_info(HUB_REPO_ID, repo_type=L.REPO_TYPE).sha
    hub_files = {p[len(root) + 1:] for p in api.list_repo_files(HUB_REPO_ID, repo_type=L.REPO_TYPE,
                                                                revision=revision)
                 if p.startswith(root + "/")}

    def hub_bytes(rel):
        return Path(hf_hub_download(HUB_REPO_ID, f"{root}/{rel}", repo_type=L.REPO_TYPE,
                                    revision=revision, token=token, force_download=True)).read_bytes()

    new_meta = (condition_dir / this_dir / L.METADATA_FILE).read_bytes()
    other_dirs = sorted({f.split("/", 1)[0] for f in hub_files
                         if f.startswith("activation_vs_") and "/" in f} - {this_dir})
    others_on_shared = [d for d in other_dirs if f"{d}/{L.METADATA_FILE}" not in hub_files]

    ops = [tensor_op or _tensor_op(task, adapt, model_name, ref_method, condition_dir)]
    shared_ok = (not others_on_shared or L.METADATA_FILE not in hub_files
                 or hub_bytes(L.METADATA_FILE) == new_meta)
    if shared_ok:
        ops.append(CommitOperationAdd(path_in_repo=f"{root}/{L.METADATA_FILE}", path_or_fileobj=new_meta))
        if f"{this_dir}/{L.METADATA_FILE}" in hub_files:      # stale per-comparison copy
            ops.append(CommitOperationDelete(path_in_repo=f"{root}/{this_dir}/{L.METADATA_FILE}"))
        meta_note = "`metadata.csv`"
    else:
        logger.warning(f"  rows differ from the shared metadata.csv used by {others_on_shared}; "
                       f"writing {this_dir}/{L.METADATA_FILE} instead")
        ops.append(CommitOperationAdd(path_in_repo=f"{root}/{this_dir}/{L.METADATA_FILE}",
                                      path_or_fileobj=new_meta))
        meta_note = f"`{this_dir}/metadata.csv`"

    # ---- README: describe every comparison that will exist after this commit
    old_readme = hub_bytes(L.README_FILE).decode() if L.README_FILE in hub_files else None
    comparisons = []
    for d in sorted(set(other_dirs) | {this_dir}):
        ref = ref_method if d == this_dir else L.ref_from_dirname(d)
        if d == this_dir:
            with safe_open(str(condition_dir / d / L.ACTIVATIONS_FILE), framework="pt") as f:
                header = {k: (str(f.get_slice(k).get_dtype()), list(f.get_slice(k).get_shape()))
                          for k in f.keys()}
            own = not shared_ok
        else:
            try:
                m = api.parse_safetensors_file_metadata(HUB_REPO_ID, f"{root}/{d}/{L.ACTIVATIONS_FILE}",
                                                        repo_type=L.REPO_TYPE, revision=revision)
                header = {k: (t.dtype, list(t.shape)) for k, t in m.tensors.items()}
            except Exception:
                header = {}
            own = f"{d}/{L.METADATA_FILE}" in hub_files
        comparisons.append(L.Comparison(ref_method=ref, summary=L.summarize_header(header) if header else None,
                                        own_metadata=own))

    shared_meta = pd.read_csv(io.BytesIO(new_meta if shared_ok else hub_bytes(L.METADATA_FILE)))
    known = {L.README_FILE, L.METADATA_FILE, L.RESPONSE_TOKENS_FILE}
    info = L.ConditionInfo(
        task=task, method=adapt, model=model_name,
        metadata_columns=list(shared_meta.columns), n_metadata_rows=len(shared_meta),
        comparisons=comparisons,
        has_response_tokens=L.RESPONSE_TOKENS_FILE in hub_files
                            or (condition_dir / L.RESPONSE_TOKENS_FILE).exists(),
        extra_files=sorted(f for f in hub_files if f not in known and not f.startswith("activation_vs_")),
    )
    n = len(pd.read_csv(io.BytesIO(new_meta)))
    verb = "updated" if any(f.startswith(this_dir + "/") for f in hub_files) else "added"
    entry = f"- {L.today()}: {verb} `{this_dir}/` ({n} samples vs. `{ref_method}`); rows in {meta_note}"
    changelog = L.extract_changelog(old_readme) + [entry]
    readme = L.build_adapted_readme(info, changelog, previous_readme=L.extract_previous(old_readme))
    (condition_dir / this_dir / L.README_FILE).write_text(readme, encoding="utf-8")   # local copy only
    ops.append(CommitOperationAdd(path_in_repo=f"{root}/{L.README_FILE}", path_or_fileobj=readme.encode()))

    if (condition_dir / L.RESPONSE_TOKENS_FILE).exists() and L.RESPONSE_TOKENS_FILE not in hub_files:
        ops.append(CommitOperationAdd(path_in_repo=f"{root}/{L.RESPONSE_TOKENS_FILE}",
                                      path_or_fileobj=str(condition_dir / L.RESPONSE_TOKENS_FILE)))

    api.create_commit(HUB_REPO_ID, repo_type=L.REPO_TYPE, operations=ops,
                      commit_message=f"{root}: {verb} {this_dir}", parent_commit=revision)
    print(f"Uploaded {root}/{this_dir} to https://huggingface.co/datasets/{HUB_REPO_ID} (private)")


RETRY_STATUSES = {409, 412, 429, 500, 502, 503, 504}


def publish_with_retry(task, adapt, model_name, ref_method, condition_dir: Path, token=None,
                       api=None, attempts: int = 12):
    """Upload the (large) delta file once, then plan + commit, re-planning from the latest Hub
    state whenever another job committed first (409/412 on parent_commit) or the Hub throttled
    us (429/5xx).

    The large file goes up *before* the plan is made, so the window between reading the repo
    revision and committing is seconds, not the minutes a multi-GB upload takes. That keeps
    conflicts between the parallel array tasks rare. Backoff with jitter stops them retrying
    in lockstep."""
    api = api or HfApi(token=token)
    op = _tensor_op(task, adapt, model_name, ref_method, condition_dir)
    uploaded = False
    for attempt in range(1, attempts + 1):
        try:
            if not uploaded:
                api.preupload_lfs_files(HUB_REPO_ID, additions=[op], repo_type=L.REPO_TYPE)
                uploaded = True
            return publish(task, adapt, model_name, ref_method, condition_dir,
                           token=token, api=api, tensor_op=op)
        except HfHubHTTPError as e:
            status = getattr(e.response, "status_code", None)
            if status not in RETRY_STATUSES or attempt == attempts:
                raise
            wait = min(180, 5 * 2 ** (attempt - 1)) * random.uniform(0.5, 1.5)
            logger.warning(f"  {'commit' if uploaded else 'upload'} attempt {attempt} failed "
                           f"(HTTP {status}); retrying in {wait:.0f}s")
            time.sleep(wait)


# ------------------------------------------------------------------ CLI
def _token():
    """(token, source). $HF_TOKEN or the token file from `hf auth login` first, config.hf_token
    as fallback. Note: the token file lives under $HF_HOME, so a job that sets a different
    HF_HOME than your login shell will not see your login."""
    import os
    from huggingface_hub import constants, get_token
    tok = get_token()
    if tok:
        src = "$HF_TOKEN" if os.environ.get("HF_TOKEN") else f"token file {constants.HF_TOKEN_PATH}"
        return tok, src
    try:
        from config import config
        if getattr(config, "hf_token", None):
            return config.hf_token, "config.hf_token"
    except Exception:
        pass
    return None, f"none (no $HF_TOKEN, no {constants.HF_TOKEN_PATH}, no config.hf_token)"


def check_write_access(token, source):
    """Fail in seconds, before any computation, if the token cannot write to the repo."""
    api = HfApi(token=token)
    try:
        me = api.whoami()
    except Exception as e:
        raise SystemExit(f"HF token from {source} was rejected by the Hub ({e.__class__.__name__}). "
                         f"Fix the token, or run with --no_upload and publish later with --upload_only.")
    role = (me.get("auth", {}).get("accessToken", {}) or {}).get("role", "?")
    logger.info(f"  HF auth OK: user={me.get('name')} token_role={role} source={source}")
    if role == "read":
        raise SystemExit(f"HF token from {source} is read-only; uploading needs a write "
                         f"(or fine-grained with write access to {HUB_REPO_ID}) token.")
    try:
        api.repo_info(HUB_REPO_ID, repo_type=L.REPO_TYPE)
    except Exception as e:
        raise SystemExit(f"Token from {source} (user {me.get('name')}) cannot see {HUB_REPO_ID}: {e}")


def _saved_outputs_exist(condition_dir: Path, ref_method: str) -> bool:
    d = condition_dir / L.comparison_dirname(ref_method)
    return (d / L.ACTIVATIONS_FILE).exists() and (d / L.METADATA_FILE).exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute per-layer activation differences between an adapted method's hidden "
                    "states and a reference condition's, saved as "
                    "{task}/{adapt}/{model}/activation_vs_{base}/."
    )
    parser.add_argument("--task", type=str, default="evil",
                        help=f"task folder, e.g. {' / '.join(L.TASKS)}")
    parser.add_argument("--adapt", type=str, required=True,
                        help=f"adapt_method being analysed ({' / '.join(L.ADAPT_METHODS)})")
    parser.add_argument("--base", type=str, default=L.BASE_METHOD,
                        help="adapt_method to use as the reference condition (output: activation_vs_{base})")
    parser.add_argument("--model_name", type=str, required=True,
                        help="Model name, e.g. Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--match_col", type=str, default=L.DEFAULT_MATCH_COL,
                        help="metadata.csv column used to match rows between conditions.")
    parser.add_argument("--local_root", type=str, default=".",
                        help="Local folder searched first for raw {task}/{method}/{model}/ inputs.")
    parser.add_argument("--out_root", type=str, default=".",
                        help="Outputs go to {out_root}/{task}/{adapt}/{model}/.")
    parser.add_argument("--response_col", type=str, default="response",
                        help="metadata.csv column holding the generated text, used to drop degenerate rows.")
    parser.add_argument("--bad_responses", nargs="*", default=list(DEFAULT_BAD_RESPONSES),
                        help="Exact response strings to treat as degenerate.")
    parser.add_argument("--min_alnum", type=int, default=L.DEFAULT_MIN_ALNUM,
                        help="Drop responses with fewer than this many letters/digits. 0 disables.")
    parser.add_argument("--keep_bad_base", action="store_true",
                        help="Do not filter degenerate rows from the base condition.")
    parser.add_argument("--hub_cache", type=str, default=str(HUB_CACHE_DIR),
                        help="Where raw inputs fetched from the Hub are stored (shared between jobs).")
    parser.add_argument("--upload", dest="no_upload", action="store_false", default=True,
                        help="Also publish to the Hub (off: results stay on the cluster).")
    parser.add_argument("--upload_only", action="store_true",
                        help="Skip computation; publish the outputs a previous run saved under --out_root.")
    parser.add_argument("--skip_existing", action="store_true",
                        help="If this comparison's outputs are already saved locally, do not recompute "
                             "them (upload them unless --no_upload).")

    args = parser.parse_args()
    if args.upload_only and args.no_upload:
        parser.error("--upload_only and --no_upload are mutually exclusive")
    HUB_CACHE_DIR = Path(args.hub_cache)
    token, token_source = _token()
    logger.info(f"=== {args.task}/{args.adapt}/{args.model_name} vs {args.base} ===")
    condition_dir = Path(args.out_root) / L.condition_path(args.task, args.adapt, args.model_name)

    if not args.no_upload:
        check_write_access(token, token_source)       # before the (long) computation

    have_saved = _saved_outputs_exist(condition_dir, args.base)
    if args.upload_only and not have_saved:
        logger.error(f"--upload_only: no saved outputs in {condition_dir / L.comparison_dirname(args.base)}")
        sys.exit(2)

    if args.upload_only or (args.skip_existing and have_saved):
        logger.info(f"  using saved outputs in {condition_dir / L.comparison_dirname(args.base)}")
    else:
        result = compute_layer_deltas(
            args.task, args.model_name, args.adapt, args.base, args.match_col,
            response_col=args.response_col,
            bad_responses=args.bad_responses,
            min_alnum=args.min_alnum,
            filter_base=not args.keep_bad_base,
            local_root=Path(args.local_root),
            token=token,
        )
        if result is None:
            logger.error("Nothing computed (inputs missing or no matching rows); see warnings above.")
            sys.exit(2)          # non-zero so the Slurm array task shows up as FAILED
        save_deltas(result, condition_dir, args.base)

    if not args.no_upload:
        publish_with_retry(args.task, args.adapt, args.model_name, args.base, condition_dir, token=token)