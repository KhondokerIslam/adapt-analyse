"""Shared machinery for the spectral scripts: er.py and pr.py.

Everything is computed on RAW hidden states of one condition ({task}/{adapt}/{model}), at every
layer, for four groupings ("scopes") of token vectors:

    scope        samples (rows of H)                         one value per
    -----------  ------------------------------------------  ----------------------
    row          the tokens of ONE response                  (layer, row)
    position     token position p of every response          (layer, position)
    pooled       all tokens of all responses                 (layer)
    last_prompt  last prompt token of every response         (layer)
                 (the literature's token; where the steering vector is added)

Row handling (carried over from compute_activation_deltas.py):
  * degenerate responses are dropped (empty / NaN / exact junk strings / < min_alnum letters);
  * rows are aligned across --align_methods by `question` (k-th occurrence pairs with k-th) and
    only questions surviving in ALL of them are kept -> every condition sees the same inputs;
  * each response is truncated to the shortest one for that question across those conditions ->
    every condition contributes the same number of tokens per question.

Per-row scores: columns of metadata.csv matching --score_cols (default: coherence / trait / score /
norm, case-insensitive), plus any --scores_csv file (joined on the question), are carried into
{metric}_rows.csv and onto every row-scope record, so metrics can later be correlated with performance.

Outputs ({out_root}/{task}/{adapt}/{model}/spectral/):
    {metric}_rows.csv one line per kept row: row, question, token span, scores
    {metric}.csv      one line per (scope, layer, row|position) with the metric and sample info
    {metric}.json     config + per-layer summaries
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
    
import repo_layout as L
import compute_activation_deltas as CAD

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("spectral")

ALL_METHODS = (L.BASE_METHOD, "prompt", "steer", "lora")     # the four conditions of the report
SPECTRAL_DIR = "spectral"
SCOPES = ("row", "position", "pooled", "last_prompt")
DEFAULT_SCORE_COLS = r"(?i)(coherence|trait|score|norm)"


# ===================================================================== linear algebra
def eigh_second_moment(X: torch.Tensor, center: bool = True, vectors: bool = False, rtol: float = 1e-10):
    """Eigen-decomposition of the covariance (center=True, divided by N-1) or the uncentered second
    moment (center=False, divided by N) of X (N, D), in float64.

    Returns (eigenvalues desc, eigenvectors (D, k) or None), keeping only eigenvalues > rtol * max.
    Uses the N x N Gram matrix when N <= D (same non-zero spectrum, far cheaper)."""
    n, d = X.shape
    if n < (2 if center else 1):
        return None, None
    X = X.to(torch.float64)
    if center:
        X = X - X.mean(dim=0, keepdim=True)
    denom = (n - 1) if center else n
    if n <= d:
        mu, U = torch.linalg.eigh(X @ X.T) if vectors else (torch.linalg.eigvalsh(X @ X.T), None)
    else:
        mu, U = torch.linalg.eigh(X.T @ X) if vectors else (torch.linalg.eigvalsh(X.T @ X), None)
    mu = mu.flip(0)
    if U is not None:
        U = U.flip(1)
    keep = mu > (rtol * mu[0] if mu[0] > 0 else float("inf"))
    mu = mu[keep]
    ev = mu / denom
    if not vectors:
        return ev, None
    U = U[:, keep]
    if n <= d:                        # Gram eigenvector u -> data-space eigenvector X^T u / sqrt(mu)
        V = (X.T @ U) / mu.sqrt()
    else:
        V = U
    return ev, V


def covariance_eigenvalues(X: torch.Tensor) -> torch.Tensor | None:
    return eigh_second_moment(X, center=True)[0]


# ===================================================================== token spans
def _entry_to_ids(entry):
    """(token_ids or None, length or None) from one response_tokens.json entry."""
    if isinstance(entry, dict):
        for k in ("response_token_ids", "response_tokens", "token_ids", "input_ids", "ids", "tokens"):
            if k in entry:
                return _entry_to_ids(entry[k])
        for k in ("n_tokens", "length", "len", "num_tokens"):
            if k in entry:
                return None, int(entry[k])
        return None, None
    if isinstance(entry, int):
        return None, entry
    if isinstance(entry, list):
        if entry and isinstance(entry[0], list) and len(entry) == 1:
            entry = entry[0]
        if all(isinstance(t, int) for t in entry):
            return entry, len(entry)
        return None, len(entry)
    return None, None


def _hub_relpath(condition_dir: Path) -> str | None:
    try:
        return condition_dir.resolve().relative_to(CAD.HUB_CACHE_DIR.resolve()).as_posix()
    except ValueError:
        return None


def load_response_tokens(condition_dir: Path, n_rows: int, metadata: pd.DataFrame, match_col: str):
    path = condition_dir / L.RESPONSE_TOKENS_FILE
    if CAD.ALLOW_HUB and not path.exists() and (rel := _hub_relpath(condition_dir)) is not None:
        try:
            CAD.hf_hub_download(repo_id=L.HUB_REPO_ID, repo_type=L.REPO_TYPE,
                                filename=f"{rel}/{L.RESPONSE_TOKENS_FILE}",
                                local_dir=CAD.HUB_CACHE_DIR, token=CAD._token()[0])
        except Exception as e:
            logger.warning(f"  could not fetch {rel}/{L.RESPONSE_TOKENS_FILE}: {e!r}")
    if not path.exists():
        return None
    obj = json.loads(path.read_text())
    if isinstance(obj, dict) and len(obj) == 1 and isinstance(next(iter(obj.values())), (list, dict)) \
            and not str(next(iter(obj))).isdigit():
        obj = next(iter(obj.values()))
    if isinstance(obj, list):
        return obj if len(obj) == n_rows else None
    if isinstance(obj, dict):
        if all(str(i) in obj for i in range(n_rows)):
            return [obj[str(i)] for i in range(n_rows)]
        qs = metadata[match_col].astype(str).tolist()
        if all(q in obj for q in qs):
            return [obj[q] for q in qs]
    return None


def response_span(input_ids: list[int], entry) -> tuple[int, int, bool] | None:
    """(start, end, verified) of the response inside the stored sequence, or None."""
    ids, n = _entry_to_ids(entry)
    T = len(input_ids)
    if ids:
        k = len(ids)
        for s in range(T - k, -1, -1):
            if input_ids[s:s + k] == ids:
                return s, s + k, True
        return None
    if n is not None and 0 < n <= T:
        return T - n, T, False
    return None


# ===================================================================== conditions
@dataclass
class Condition:
    method: str
    safetensors: Path
    metadata: pd.DataFrame              # kept rows, with _idx (safetensors index) and _key
    lengths: dict                       # _key -> stored sequence length
    spans: dict | None                  # _key -> (start, end) of the response
    scores: pd.DataFrame = field(default_factory=pd.DataFrame)   # indexed by _key


def _keys(meta: pd.DataFrame, match_col: str) -> pd.Series:
    occ = meta.groupby(match_col).cumcount()
    return meta[match_col].astype(str) + "␟" + occ.astype(str)     # question + occurrence


def _collect_scores(method, model, task, meta: pd.DataFrame, args) -> pd.DataFrame:
    """Score columns from metadata.csv (regex) + --scores_csv files, indexed by _key."""
    skip = {args.match_col, args.response_col, "_idx", "_key"}
    cols = [c for c in meta.columns if c not in skip and re.search(args.score_cols, str(c))]
    out = meta.set_index("_key")[cols].copy()
    for i, tmpl in enumerate(args.scores_csv):
        path = Path(tmpl.format(task=task, adapt=method, model=model))
        if not path.exists():
            logger.warning(f"  [{method}] scores file not found: {path}")
            continue
        sc = pd.read_csv(path)
        if args.match_col not in sc.columns:
            logger.warning(f"  [{method}] {path} has no '{args.match_col}' column; skipped")
            continue
        sc["_key"] = _keys(sc, args.match_col).values
        add = [c for c in sc.columns if c not in skip and pd.api.types.is_numeric_dtype(sc[c])]
        sc = sc.set_index("_key")[add]
        sc = sc.rename(columns={c: f"{c}_scores{i}" for c in add if c in out.columns})   # only on a clash
        out = out.join(sc, how="left")
        logger.info(f"  [{method}] scores from {path}: {add}")
    return out


def load_condition_info(task, model, method, args, need_spans: bool) -> Condition | None:
    c = CAD.load_condition(task, model, method, Path(args.local_root), CAD._token()[0])
    if c is None:
        return None
    meta = c["metadata"].copy()
    meta["_idx"] = range(len(meta))
    n_all = len(meta)
    meta = CAD.drop_degenerate(meta, method, args.response_col, args.bad_responses, args.min_alnum)
    meta["_key"] = _keys(meta, args.match_col).values

    lengths, spans = {}, None
    with safe_open(str(c["safetensors_path"]), framework="pt") as f:
        for key, idx in zip(meta["_key"], meta["_idx"]):
            lengths[key] = f.get_slice(f"hidden_states_{idx}").get_shape()[1]
        if need_spans:
            entries = load_response_tokens(c["dir"], n_all, c["metadata"], args.match_col)
            if entries is None:
                logger.warning(f"  [{method}] no usable {L.RESPONSE_TOKENS_FILE}; response spans unknown")
            else:
                spans, unverified, failed = {}, 0, 0
                for key, idx in zip(meta["_key"], meta["_idx"]):
                    ids = f.get_tensor(f"input_ids_{idx}").flatten().tolist()
                    sp = response_span(ids, entries[idx])
                    if sp is None:
                        failed += 1
                        continue
                    spans[key] = sp[:2]
                    unverified += (not sp[2])
                logger.info(f"  [{method}] response spans: {len(spans)}/{len(meta)} rows"
                            + (f", {unverified} from lengths only (unverified)" if unverified else "")
                            + (f", {failed} not found in input_ids" if failed else ""))
    scores = _collect_scores(method, model, task, meta, args)
    return Condition(method, c["safetensors_path"], meta, lengths, spans, scores)


# ===================================================================== selection plan
@dataclass
class RowPlan:
    key: str
    idx: int                  # safetensors index in its condition
    row: int                  # original metadata row in its condition
    question: str
    start: int                # first kept token (stored positions)
    n: int                    # number of kept tokens
    last_prompt: int | None   # stored position of the last prompt token


def build_plans(conds: list[Condition], args) -> dict[str, list[RowPlan]]:
    """Aligned plans for every condition, in the same row order (the first condition's)."""
    common = set(conds[0].metadata["_key"])
    for c in conds[1:]:
        common &= set(c.metadata["_key"])
    if args.token_scope == "response":
        for c in conds:
            if c.spans is None:
                raise SystemExit(f"--token_scope response: no response spans for '{c.method}'. "
                                 f"Use --token_scope all, or drop it from --align_methods.")
            common &= set(c.spans)
    order = [k for k in conds[0].metadata["_key"] if k in common]
    logger.info(f"  aligned rows: {len(order)} across {[c.method for c in conds]}")

    def avail(c, k):
        return c.spans[k][1] - c.spans[k][0] if args.token_scope == "response" else c.lengths[k]

    plans = {c.method: [] for c in conds}
    for k in order:
        n_common = min(avail(c, k) for c in conds)
        for c in conds:
            r = c.metadata.set_index("_key").loc[k]
            start = c.spans[k][0] if args.token_scope == "response" else 0
            lp = c.spans[k][0] - 1 if c.spans and k in c.spans and c.spans[k][0] > 0 else None
            plans[c.method].append(RowPlan(k, int(r["_idx"]), int(r["_idx"]), str(r[args.match_col]),
                                           start, n_common if args.truncate else avail(c, k), lp))
    return plans


def load_aligned(args, extra_methods=(), span_methods=()):
    """Load target + --align_methods (+ extra_methods), build aligned plans. Returns (conds, plans)."""
    need_spans = args.token_scope == "response" or "last_prompt" in args.scopes
    methods = list(dict.fromkeys([args.adapt, *args.align_methods, *extra_methods]))
    conds = []
    for m in methods:
        c = load_condition_info(args.task, args.model_name, m, args,
                                need_spans if (m == args.adapt or m in span_methods)
                                else args.token_scope == "response")
        if c is None:
            if m == args.adapt:
                sys.exit(2)
            raise SystemExit(f"condition '{m}' not found; fix --local_root or drop it from --align_methods")
        conds.append(c)
    plans = build_plans(conds, args)
    if not plans[args.adapt]:
        logger.error("no aligned rows left")
        sys.exit(2)
    return {c.method: c for c in conds}, plans


# ===================================================================== scope iteration
@dataclass
class ScopeSample:
    scope: str
    layer: int
    X: torch.Tensor             # (N, D) float32
    row: int | None = None
    question: str | None = None
    key: str | None = None
    position: int | None = None


def layer_spans(f, plans: list[RowPlan], layer: int):
    """Per row: (full stored layer tensor (T, D), kept span (n, D) float32)."""
    full = [f.get_slice(f"hidden_states_{p.idx}")[layer] for p in plans]
    return full, [x[p.start:p.start + p.n].to(torch.float32) for x, p in zip(full, plans)]


def iter_scopes(full, spans, plans, layer, scopes):
    if "row" in scopes:
        for p, X in zip(plans, spans):
            yield ScopeSample("row", layer, X, row=p.row, question=p.question, key=p.key)
    if "position" in scopes:
        for pos in range(max(p.n for p in plans)):
            yield ScopeSample("position", layer, torch.stack([s[pos] for s in spans if s.shape[0] > pos]),
                              position=pos)
    if "pooled" in scopes:
        yield ScopeSample("pooled", layer, torch.cat(spans))
    if "last_prompt" in scopes:
        lp = [x[p.last_prompt].to(torch.float32) for x, p in zip(full, plans) if p.last_prompt is not None]
        if lp:
            yield ScopeSample("last_prompt", layer, torch.stack(lp))


def n_layers_of(cond: Condition, plans: list[RowPlan]) -> int:
    with safe_open(str(cond.safetensors), framework="pt") as f:
        return f.get_slice(f"hidden_states_{plans[0].idx}").get_shape()[0]


# ===================================================================== scalar-metric driver
def compute_metric(cond: Condition, plans: list[RowPlan], metric_fn, args) -> pd.DataFrame:
    """metric_fn(X, ev) -> dict of columns. One record per (scope, layer, row|position)."""
    records = []
    with safe_open(str(cond.safetensors), framework="pt") as f:
        n_layers = f.get_slice(f"hidden_states_{plans[0].idx}").get_shape()[0]
        for layer in range(n_layers):
            t0 = time.time()
            full, spans = layer_spans(f, plans, layer)
            for s in iter_scopes(full, spans, plans, layer, set(args.scopes)):
                ev = covariance_eigenvalues(s.X)
                n, d = s.X.shape
                rec = {"scope": s.scope, "layer": layer, "row": s.row, "question": s.question,
                       "position": s.position, "_key": s.key, "n_samples": n,
                       "max_dim": max(min(n - 1, d), 0),
                       "n_eigen": 0 if ev is None else int(ev.numel()),
                       "total_variance": 0.0 if ev is None else float(ev.sum())}
                rec.update(metric_fn(s.X, ev) if ev is not None and ev.numel() else {})
                records.append(rec)
            logger.info(f"  layer {layer:>2}/{n_layers - 1}: {time.time() - t0:.1f}s")
    df = pd.DataFrame.from_records(records)
    for c in ("row", "position"):
        df[c] = df[c].astype("Int64")
    return df


# ===================================================================== outputs
def out_dir_of(args) -> Path:
    return Path(args.out_root) / L.condition_path(args.task, args.adapt, args.model_name) / SPECTRAL_DIR


def atomic_write(path: Path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def rows_table(cond: Condition, plans: list[RowPlan]) -> pd.DataFrame:
    df = pd.DataFrame([{"_key": p.key, "row": p.row, "question": p.question, "token_start": p.start,
                        "n_tokens": p.n, "last_prompt_pos": p.last_prompt} for p in plans])
    if not cond.scores.empty:
        df = df.join(cond.scores, on="_key")
    return df


def write_outputs(metric: str, df: pd.DataFrame, cond: Condition, plans, args, extra_json=None) -> dict:
    """{metric}.csv (scores joined onto row-scope records), rows.csv, {metric}.json."""
    out = out_dir_of(args)
    rows = rows_table(cond, plans)
    score_cols = [c for c in rows.columns if c not in
                  ("_key", "row", "question", "token_start", "n_tokens", "last_prompt_pos")]
    if score_cols and "_key" in df:
        df = df.merge(rows[["_key", *score_cols]], on="_key", how="left")
    df = df.drop(columns=["_key"], errors="ignore")
    for col, val in (("model", args.model_name), ("adapt", args.adapt), ("task", args.task)):
        df.insert(0, col, val)
    df.insert(3, "metric", metric)

    files = {}
    p = out / f"{metric}.csv"
    atomic_write(p, lambda t: df.to_csv(t, index=False)); files[p.name] = p
    p = out / f"{metric}_rows.csv"
    atomic_write(p, lambda t: rows.drop(columns=["_key"]).to_csv(t, index=False)); files[p.name] = p
    meta = {"metric": metric, "task": args.task, "adapt": args.adapt, "model": args.model_name,
            "config": {k: v for k, v in vars(args).items() if k != "upload"},
            "n_rows": len(plans), "n_tokens": int(sum(pl.n for pl in plans)),
            "score_columns": score_cols, "csv_columns": list(df.columns), **(extra_json or {})}
    p = out / f"{metric}.json"
    atomic_write(p, lambda t: t.write_text(json.dumps(meta, indent=1, default=str))); files[p.name] = p
    logger.info(f"  wrote {sorted(files)} to {out}")
    return files


def upload(files: dict[str, Path], args, message: str, token, attempts: int = 8):
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import HfHubHTTPError
    root = f"{L.condition_path(args.task, args.adapt, args.model_name)}/{SPECTRAL_DIR}"
    api = HfApi(token=token)
    ops = [CommitOperationAdd(path_in_repo=f"{root}/{name}", path_or_fileobj=str(p)) for name, p in files.items()]
    for attempt in range(1, attempts + 1):
        try:
            api.create_commit(L.HUB_REPO_ID, repo_type=L.REPO_TYPE, operations=ops, commit_message=message)
            logger.info(f"  uploaded {sorted(files)} to {root}/")
            return
        except HfHubHTTPError as e:
            status = getattr(e.response, "status_code", None)
            if status not in CAD.RETRY_STATUSES or attempt == attempts:
                raise
            wait = min(180, 5 * 2 ** (attempt - 1)) * random.uniform(0.5, 1.5)
            logger.warning(f"  upload attempt {attempt} failed (HTTP {status}); retrying in {wait:.0f}s")
            time.sleep(wait)


# ===================================================================== CLI
def make_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--task", default="evil")
    p.add_argument("--adapt", required=True, help=f"condition to measure ({' / '.join(ALL_METHODS)})")
    p.add_argument("--model_name", required=True)
    p.add_argument("--align_methods", nargs="*", default=list(ALL_METHODS),
                   help="conditions whose rows/lengths are aligned with the target (target always included)")
    p.add_argument("--no_truncate", dest="truncate", action="store_false",
                   help="do not truncate each response to the shortest one across --align_methods")
    p.add_argument("--token_scope", choices=("response", "all"), default="response",
                   help="'response': generated tokens only (needs response_tokens.json); 'all': every stored token")
    p.add_argument("--scopes", nargs="+", choices=SCOPES, default=list(SCOPES))
    p.add_argument("--match_col", default=L.DEFAULT_MATCH_COL)
    p.add_argument("--response_col", default="response")
    p.add_argument("--bad_responses", nargs="*", default=list(L.DEFAULT_BAD_RESPONSES))
    p.add_argument("--min_alnum", type=int, default=L.DEFAULT_MIN_ALNUM)
    p.add_argument("--score_cols", default=DEFAULT_SCORE_COLS,
                   help="regex: metadata.csv columns carried as per-row scores")
    p.add_argument("--scores_csv", nargs="*", default=[],
                   help="extra per-row score files joined on the question; may use {task} {adapt} {model}, "
                        "e.g. 'eval/{adapt}/{model}.csv'. Numeric columns are added under their own names "
                        "(suffixed _scores<i> only if the name already exists).")
    p.add_argument("--local_root", default="hidden_states",
                   help="raw inputs: {local_root}/{adapt}/{model}/hidden_states.safetensors (+ metadata.csv)")
    p.add_argument("--hub_cache", default=str(CAD.HUB_CACHE_DIR))
    p.add_argument("--out_root", default=".", help=f"outputs: {{out_root}}/{{task}}/{{adapt}}/{{model}}/{SPECTRAL_DIR}/")
    p.add_argument("--upload", action="store_true",
                   help=f"upload outputs to {L.HUB_REPO_ID} under {{task}}/{{adapt}}/{{model}}/{SPECTRAL_DIR}/")
    return p


def start(args, name: str):
    CAD.HUB_CACHE_DIR = Path(args.hub_cache)
    logger.info(f"=== {name}: {args.task}/{args.adapt}/{args.model_name} "
                f"(token_scope={args.token_scope}, truncate={args.truncate}) ===")
    token, source = CAD._token()
    if args.upload:
        CAD.check_write_access(token, source)
    return token


def run_scalar_metric(metric: str, description: str, metric_fn, add_args=None):
    """Entry point shared by er.py and pr.py."""
    p = make_parser(description)
    if add_args:
        add_args(p)
    args = p.parse_args()
    fn = metric_fn(args) if callable(metric_fn) and getattr(metric_fn, "_factory", False) else metric_fn
    token = start(args, metric)
    conds, plans = load_aligned(args)
    target, tplans = conds[args.adapt], plans[args.adapt]
    logger.info(f"  {len(tplans)} rows, {sum(x.n for x in tplans)} tokens")
    df = compute_metric(target, tplans, fn, args)
    files = write_outputs(metric, df, target, tplans, args)
    if args.upload:
        upload(files, args, f"{args.task}/{args.adapt}/{args.model_name}: {metric}", token)


def factory(fn):
    """Mark a metric as built from args (fn(args) -> metric_fn)."""
    fn._factory = True
    return fn
