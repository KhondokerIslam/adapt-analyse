"""Shared layout conventions + README builders for the khondoker/adapt-analyse repo.

New layout (one folder per condition):

    {task}/{adapt_method}/{model_name}/
        README.md
        metadata.csv                         # row i <-> sample i in every activation_vs_*
        response_tokens.json
        activation_vs_{ref_method}/
            hidden_states.safetensors        # delta_* tensors vs. {task}/{ref_method}/{model_name}
            [metadata.csv]                   # only if this comparison kept a different row set

    {task}/base/{model_name}/                # reference condition keeps its raw activations
        README.md
        hidden_states.safetensors            # raw hidden_states_{i} / input_ids_{i}
        metadata.csv
        response_tokens.json

Used by both migrate_repo.py (one-off restructure) and compute_activation_deltas.py
(new runs write straight into this layout).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

HUB_REPO_ID = "khondoker/adapt-analyse"
REPO_TYPE = "dataset"

TASKS = ("evil", "CLaS-Bench")
BASE_METHOD = "base"
ADAPT_METHODS = ("prompt", "steer", "lora")
MODEL_NAMES = ("Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct")

ACTIVATIONS_FILE = "hidden_states.safetensors"
METADATA_FILE = "metadata.csv"
RESPONSE_TOKENS_FILE = "response_tokens.json"
README_FILE = "README.md"

# Defaults of the delta computation, documented in every README.
DEFAULT_MATCH_COL = "question"
DEFAULT_BAD_RESPONSES = ["://"]
DEFAULT_MIN_ALNUM = 1

CHANGELOG_START = "<!-- changelog:start -->"
CHANGELOG_END = "<!-- changelog:end -->"
PREVIOUS_START = "<!-- previous-readme:start -->"
PREVIOUS_END = "<!-- previous-readme:end -->"


# --------------------------------------------------------------------------- paths
def condition_path(task: str, method: str, model: str) -> str:
    return f"{task}/{method}/{model}"


def comparison_dirname(ref_method: str) -> str:
    """activation_vs_base, activation_vs_steer_misaligned_2, ..."""
    return "activation_vs_" + ref_method.replace("/", "_")


def ref_from_dirname(dirname: str) -> str:
    """Inverse of comparison_dirname for known methods; falls back to the raw suffix."""
    for m in (BASE_METHOD, *ADAPT_METHODS):
        if comparison_dirname(m) == dirname:
            return m
    return dirname[len("activation_vs_"):]


def comparison_path(task: str, method: str, model: str, ref_method: str) -> str:
    return f"{condition_path(task, method, model)}/{comparison_dirname(ref_method)}"


# --------------------------------------------------------------- tensor summaries
@dataclass
class TensorSummary:
    """Shape summary of a hidden_states.safetensors file, built from its header only."""
    kind: str                      # "delta" or "raw"
    n_samples: int
    n_layers: int | None = None
    hidden_dim: int | None = None
    dtype: str | None = None
    keys: list[str] = field(default_factory=list)   # key families, e.g. delta_cosine_{i}


def summarize_header(tensor_info: dict[str, tuple[str, list[int]]]) -> TensorSummary:
    """tensor_info: {key: (dtype, shape)} - from a safetensors header (hub or local)."""
    families: dict[str, list[int]] = {}
    for key in tensor_info:
        m = re.fullmatch(r"(.+)_(\d+)", key)
        if m:
            families.setdefault(m.group(1), []).append(int(m.group(2)))
    if "delta_hidden_states" in families:
        kind, main = "delta", "delta_hidden_states"
    elif "hidden_states" in families:
        kind, main = "raw", "hidden_states"
    else:
        return TensorSummary(kind="unknown", n_samples=0,
                             keys=sorted(f"{k}_{{i}}" for k in families))
    idx = sorted(families[main])
    dtype, shape = tensor_info[f"{main}_{idx[0]}"]
    return TensorSummary(
        kind=kind,
        n_samples=len(idx),
        n_layers=shape[0] if len(shape) == 3 else None,
        hidden_dim=shape[-1] if len(shape) == 3 else None,
        dtype=str(dtype),
        keys=sorted(f"{k}_{{i}}" for k in families),
    )


# ------------------------------------------------------------------ README pieces
@dataclass
class Comparison:
    ref_method: str
    summary: TensorSummary | None
    own_metadata: bool = False      # activation_vs_X/metadata.csv present


@dataclass
class ConditionInfo:
    task: str
    method: str
    model: str
    metadata_columns: list[str] | None = None
    n_metadata_rows: int | None = None
    comparisons: list[Comparison] = field(default_factory=list)
    raw: TensorSummary | None = None          # only for the base/reference condition
    has_response_tokens: bool = True
    extra_files: list[str] = field(default_factory=list)


def _fmt(v) -> str:
    return "?" if v is None else str(v)


def _shape_line(s: TensorSummary | None) -> str:
    if s is None:
        return "shape summary unavailable"
    return (f"N = {_fmt(s.n_samples)} samples, L = {_fmt(s.n_layers)} layers, "
            f"D = {_fmt(s.hidden_dim)} hidden dim, dtype `{_fmt(s.dtype)}`")


def _comparison_section(info: ConditionInfo, c: Comparison) -> str:
    d = comparison_dirname(c.ref_method)
    ref = condition_path(info.task, c.ref_method, info.model)
    own = (f"\nThis comparison kept a different row set from the top-level `metadata.csv`, "
           f"so use `{d}/metadata.csv` to align its rows.\n") if c.own_metadata else ""
    return f"""### `{d}/hidden_states.safetensors`

Differences between this condition and the reference condition `{ref}`.
{_shape_line(c.summary)}.
{own}
For each sample `i` (row `i` of the matching metadata file), with `h_adapt` and `h_ref` the per-layer
hidden states of the two conditions at the same token positions:

| key | shape | definition |
|---|---|---|
| `delta_hidden_states_{{i}}` | `(L, T_i, D)` | `h_adapt - h_ref` |
| `delta_magnitude_{{i}}` | `(L, T_i)` | `‖h_adapt - h_ref‖₂` over the hidden dimension |
| `delta_cosine_{{i}}` | `(L, T_i)` | `cos(h_adapt, h_ref)`: similarity of the two activations, not of the delta |
| `input_ids_{{i}}` | `(T_i,)` | token ids of the adapted sequence, truncated to `T_i` |
"""


def _method_section(ref_method: str) -> str:
    return f"""### How the deltas are computed

1. **Row filtering.** Degenerate responses are dropped from both conditions (from the reference too,
   unless `--keep_bad_base` was used). A response is degenerate if it is empty or NaN, exactly equals
   one of `{DEFAULT_BAD_RESPONSES}`, or contains fewer than `{DEFAULT_MIN_ALNUM}` letter/digit
   characters.
2. **Row pairing.** The remaining rows are paired by an inner join on the `{DEFAULT_MATCH_COL}`
   column. Rows without a partner in the reference condition are dropped.
3. **Token alignment.** Token positions are compared by index from the start of the sequence.
   `T_i = min(T_adapt, T_ref)`: if the reference is shorter, the adapted sequence (and its
   `input_ids`) is truncated to the reference length. Index-based alignment only compares the same
   tokens where both sequences share a prefix. If the adaptation changes the prompt (for example, an
   added system prompt), position `k` can hold different tokens in the two conditions.
4. **Precision.** Both tensors are cast to `float32` before differencing, so all deltas are `float32`
   regardless of the extraction dtype.

Reference condition for the default run: `{ref_method}`.
"""


def _changelog_block(entries: list[str]) -> str:
    body = "\n".join(entries) if entries else "- (no entries)"
    return f"## Changelog\n\n{CHANGELOG_START}\n{body}\n{CHANGELOG_END}\n"


def _previous_block(previous_readme: str | None) -> str:
    if not previous_readme or not previous_readme.strip():
        return ""
    # never nest an older "previous README" block inside a new one
    prev = extract_previous(previous_readme) or previous_readme
    return (f"\n{PREVIOUS_START}\n<details>\n<summary>README before the restructure "
            f"(kept for reference)</summary>\n\n{prev.strip()}\n\n</details>\n{PREVIOUS_END}\n")


def extract_changelog(readme: str | None) -> list[str]:
    if not readme or CHANGELOG_START not in readme:
        return []
    body = readme.split(CHANGELOG_START, 1)[1].split(CHANGELOG_END, 1)[0]
    lines = [ln for ln in body.strip("\n").splitlines() if ln.strip() and ln.strip() != "- (no entries)"]
    # regroup into top-level entries ("- ..." plus indented continuation lines)
    entries, cur = [], []
    for ln in lines:
        if ln.startswith("- ") and cur:
            entries.append("\n".join(cur)); cur = []
        cur.append(ln)
    if cur:
        entries.append("\n".join(cur))
    return entries


def extract_previous(readme: str | None) -> str | None:
    if not readme or PREVIOUS_START not in readme:
        return None
    block = readme.split(PREVIOUS_START, 1)[1].split(PREVIOUS_END, 1)[0]
    m = re.search(r"</summary>\s*(.*?)\s*</details>", block, flags=re.S)
    return m.group(1) if m else block


def _loading_snippet(info: ConditionInfo, tensor_rel: str, key: str) -> str:
    root = condition_path(info.task, info.method, info.model)
    return f"""## Loading

```python
import pandas as pd
from huggingface_hub import hf_hub_download
from safetensors import safe_open

repo, root = "{HUB_REPO_ID}", "{root}"
get = lambda f: hf_hub_download(repo, f"{{root}}/{{f}}", repo_type="{REPO_TYPE}")

meta = pd.read_csv(get("{METADATA_FILE}"))
with safe_open(get("{tensor_rel}"), framework="pt") as f:
    x0 = f.get_tensor("{key}")      # sample 0 <-> meta.iloc[0]
```
"""


def build_adapted_readme(info: ConditionInfo, changelog: list[str],
                         previous_readme: str | None = None) -> str:
    root = condition_path(info.task, info.method, info.model)
    rows = [f"| `{METADATA_FILE}` | One row per kept sample. Row `i` matches sample `i` in every "
            f"`activation_vs_*/` file (unless that folder has its own `metadata.csv`). |"]
    for c in info.comparisons:
        rows.append(f"| `{comparison_dirname(c.ref_method)}/{ACTIVATIONS_FILE}` | Activation deltas "
                    f"vs. `{c.ref_method}` ({_fmt(c.summary.n_samples if c.summary else None)} samples). |")
    if info.has_response_tokens:
        rows.append(f"| `{RESPONSE_TOKENS_FILE}` | Response tokens recorded at extraction time "
                    f"(carried over unchanged). |")
    for f in info.extra_files:
        rows.append(f"| `{f}` | Carried over unchanged from the previous layout. |")
    rows.append(f"| `{README_FILE}` | This file. |")

    cols = (", ".join(f"`{c}`" for c in info.metadata_columns)
            if info.metadata_columns else "(not inspected)")
    comps = "\n".join(_comparison_section(info, c) for c in info.comparisons) or "_No comparisons yet._\n"
    first_ref = info.comparisons[0].ref_method if info.comparisons else BASE_METHOD
    snippet = _loading_snippet(
        info, f"{comparison_dirname(first_ref)}/{ACTIVATIONS_FILE}", "delta_hidden_states_0")

    return f"""# {info.task} · {info.method} · {info.model}

Activations of `{info.model}` adapted with **{info.method}** on the **{info.task}** task,
stored as differences from one or more reference conditions. Path in repo: `{root}/`.

## Contents

| path | content |
|---|---|
{chr(10).join(rows)}

## `{METADATA_FILE}`

The adapted condition's metadata, restricted to the rows kept for the activation deltas and
ordered as in `activation_vs_*/` (this file was `activation/metadata_after_delta.csv` before the
restructure). Rows: {_fmt(info.n_metadata_rows)}. Columns: {cols}.

## Activation deltas

{comps}
{_method_section(first_ref)}
{snippet}
{_changelog_block(changelog)}{_previous_block(previous_readme)}"""


def build_base_readme(info: ConditionInfo, changelog: list[str],
                      previous_readme: str | None = None) -> str:
    root = condition_path(info.task, info.method, info.model)
    cols = (", ".join(f"`{c}`" for c in info.metadata_columns)
            if info.metadata_columns else "(not inspected)")
    extra = "".join(f"| `{f}` | Carried over unchanged from the previous layout. |\n" for f in info.extra_files)
    rt = (f"| `{RESPONSE_TOKENS_FILE}` | Response tokens recorded at extraction time "
          f"(carried over unchanged). |\n") if info.has_response_tokens else ""
    return f"""# {info.task} · {info.method} · {info.model}

Unadapted reference condition for `{info.model}` on the **{info.task}** task. Path in repo: `{root}/`.
Other conditions' `activation_vs_{info.method}/` folders are computed against these raw activations,
so this folder keeps the full hidden states.

## Contents

| path | content |
|---|---|
| `{ACTIVATIONS_FILE}` | Raw per-layer hidden states. {_shape_line(info.raw)}. |
| `{METADATA_FILE}` | One row per sample, unfiltered. Row `i` matches sample `i` in `{ACTIVATIONS_FILE}`. |
{rt}{extra}| `{README_FILE}` | This file. |

## `{ACTIVATIONS_FILE}`

| key | shape | definition |
|---|---|---|
| `hidden_states_{{i}}` | `(L, T_i, D)` | hidden states of sample `i` at every layer |
| `input_ids_{{i}}` | `(T_i,)` | token ids of sample `i` |

`{METADATA_FILE}` has {_fmt(info.n_metadata_rows)} rows. Columns: {cols}.
Degenerate responses are **not** removed here. The delta computation filters them when it pairs rows.

{_loading_snippet(info, ACTIVATIONS_FILE, "hidden_states_0")}
{_changelog_block(changelog)}{_previous_block(previous_readme)}"""


def today() -> str:
    return date.today().isoformat()