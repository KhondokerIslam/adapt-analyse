"""Models, judges, and paths shared by the whole pipeline.

Every script runs with the run folder (RUN_DIR in pipeline.env) as working directory.
All relative paths below therefore point into the run folder.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = ("Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct")
N_LAYERS = {"Qwen/Qwen2.5-7B-Instruct": 28, "meta-llama/Llama-3.1-8B-Instruct": 32}
HIDDEN = {"Qwen/Qwen2.5-7B-Instruct": 3584, "meta-llama/Llama-3.1-8B-Instruct": 4096}
JUDGES = ("Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct", "meta-llama/Llama-3.1-70B-Instruct")
SPAN_JUDGE = "Qwen/Qwen2.5-7B-Instruct"
FILTER_JUDGE = "meta-llama/Llama-3.3-70B-Instruct"      # scores the contrastive responses

METHODS = ("base", "prompt", "steer", "lora")
ABLATED = ("prompt", "steer", "lora")  # Base has no adaptation to remove
SCORE_TYPES = ("trait", "coherence")
MIN_COHERENCE = 50                   # below this, merge_scores.py prints a warning


def vector_path(model):
    """v_l - v_(l-1): what each layer adds, so that steering all layers sums up to v_L."""
    return f"vectors/{model}/response_avg_diff_incremental.pt"


def raw_vector_path(model):
    """v_l of Chen et al., before taking layer differences."""
    return f"vectors/{model}/response_avg_diff.pt"


def adapter_path(model):
    return f"adapters/{model}"


def response_path(method, model, layer=None):
    return (f"response/{method}/{model}.csv" if layer is None
            else f"response/{method}/causal/{model}/turnoff/layer_{layer}.csv")


def eval_path(method, model, layer=None):
    return "eval" + response_path(method, model, layer)[len("response"):]


def part_path(judge, method, model, layer=None):
    """One score file per judge. Judges never share a file, so no file lock is needed."""
    return f"eval_parts/{judge.replace('/', '__')}" + response_path(method, model, layer)[len("response"):]


def layers_of(model):
    return ["none", *range(N_LAYERS[model])]


def conditions(scope):
    """(method, model, layer) of everything that has to be generated and judged."""
    if scope == "main":
        return [(m, mod, None) for mod in MODELS for m in METHODS]
    return [(m, mod, l) for mod in MODELS for m in ABLATED for l in layers_of(mod)]


def positive_instruction():
    return json.loads(Path("configs/support.json").read_text(encoding="utf-8"))["instruction"][0]["pos"]


def eval_questions():
    return json.loads(Path("configs/support.json").read_text(encoding="utf-8"))["eval_questions"]


def check_input(messages, method):
    """Only Prompting may see an instruction. All other methods extend Base (user turn only)."""
    roles = [m["role"] for m in messages]
    if method == "prompt":
        if roles != ["system", "user"] or messages[0]["content"].strip() != positive_instruction().strip():
            raise ValueError(f"prompt: expected the positive instruction plus the question, got {roles}")
    elif roles != ["user"]:
        raise ValueError(f"{method} must extend Base (user turn only), got roles {roles}")


def judge_score(v):
    """0-100; REFUSAL -> 0; missing or unparseable -> NaN."""
    import pandas as pd
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return float("nan")
    if isinstance(v, str) and "REFUSAL" in v.upper():
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def score_matrices(df, judges=JUDGES):
    """(trait, coherence), each rows x judges on 0-100."""
    import numpy as np
    return tuple(np.column_stack([df[f"{k}_{j}"].map(judge_score) for j in judges]).astype(float)
                 for k in SCORE_TYPES)


def trait_coherence_score(trait, coherence):
    """Eq. 3.2 and 3.3: gated mean per judge, then the mean over judges, rounded to two
    decimals as in the existing normalized_score columns."""
    import numpy as np
    import warnings
    s = np.where(trait == 0, 0.0, (trait + coherence) / 200.0)
    s[np.isnan(trait) | np.isnan(coherence)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.round(np.nanmean(s, axis=1), 2)


def write_csv(df, path):
    """Write next to the target, then rename: a killed job never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
