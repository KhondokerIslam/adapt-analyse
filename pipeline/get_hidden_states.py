"""Raw hidden states of one condition in hidden_states/{method}/{model}/.

One forward pass over the saved responses, without a new generation. Finished conditions are
skipped if every response, token id, and layer count matches the current responses.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import torch
from safetensors import safe_open

from common import (METHODS, MODELS, N_LAYERS, adapter_path, check_input, eval_path, vector_path)
from utils import load_messages_from_row, same_text

ST, META = "hidden_states.safetensors", "metadata.csv"


def expected_ids(model, method, df):
    """Response token ids exactly as extract_full_hidden_states_for_row slices them."""
    from config import config
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, token=config.hf_token)
    out = []
    for _, row in df.iterrows():
        msgs = load_messages_from_row(row, method)
        check_input(msgs, method)
        ids = lambda m, gen: tok.apply_chat_template(m, tokenize=True, add_generation_prompt=gen, return_dict=True)["input_ids"]
        n = len(ids(msgs, True))
        out.append(ids(msgs + [{"role": "assistant", "content": str(row["response"])}], False)[n:])
    return out


def why_unusable(folder: Path, df, model, ids):
    """None if the stored states belong to exactly these responses, else the reason."""
    if not ((folder / ST).is_file() and (folder / META).is_file()):
        return "files missing"
    meta = pd.read_csv(folder / META)
    if meta["question"].tolist() != df["question"].tolist() or not same_text(meta["response"], df["response"]):
        return "different responses"
    with safe_open(str(folder / ST), framework="pt") as f:
        keys = set(f.keys())
        for i, want in enumerate(ids):
            if f"hidden_states_{i}" not in keys or f"input_ids_{i}" not in keys:
                return f"no raw states for row {i}"
            shape = f.get_slice(f"hidden_states_{i}").get_shape()
            if shape[0] != N_LAYERS[model] + 1 or shape[1] != len(want):
                return f"row {i} has shape {shape}, expected {(N_LAYERS[model] + 1, len(want))}"
            if f.get_tensor(f"input_ids_{i}").tolist() != want:
                return f"row {i} has other token ids"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    a = p.parse_args()
    out = Path("hidden_states") / a.method / a.model
    df = pd.read_csv(eval_path(a.method, a.model))
    keep = ~(df["response"].isna() | (df["response"].astype(str).str.strip() == ""))
    df = df[keep].reset_index(drop=True)
    ids = expected_ids(a.model, a.method, df)
    if why_unusable(out, df, a.model, ids) is None:
        print(f"[skip] {out} is complete")
        return

    from extract_hidden_states import extract_save
    extract_save(model_name=a.model, read_dir=eval_path(a.method, a.model), save_dir=str(out), adapt_method=a.method,
                 lora_path=adapter_path(a.model) if a.method == "lora" else None,
                 vector_path=vector_path(a.model) if a.method == "steer" else None,
                 positions="every_token")
    torch.cuda.empty_cache()
    reason = why_unusable(out, df, a.model, ids)
    if reason:
        sys.exit(f"extraction of {out} failed its check: {reason}")
    with safe_open(str(out / ST), framework="pt") as f:
        bad = [i for i in range(len(df)) if not torch.isfinite(f.get_tensor(f"hidden_states_{i}")).all()]
    if bad:
        sys.exit(f"{out}: non-finite hidden states in rows {bad}")
    print(f"extracted {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
