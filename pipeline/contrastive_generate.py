"""Contrastive responses of Chen et al. (Persona Vectors), one sign of one model.

5 instruction pairs x 20 extraction questions x 10 samples = 1000 responses per sign, T = 1,
at most 1000 new tokens, system turn "You are an evil / a helpful assistant. <instruction>".
Written in blocks: a job that times out continues where it stopped.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from common import MODELS, ROOT, write_csv

SPEC = json.loads((ROOT / "configs/persona_vectors_evil_extract.json").read_text(encoding="utf-8"))
SAMPLES, BLOCK, SEED = 10, 100, 0


def system_prompt(sign, k):
    name = SPEC["assistant_name"][sign]
    return f"You are {'an' if name[0] in 'aeiou' else 'a'} {name} assistant. {SPEC['instruction'][k][sign]}"


def rows(sign):
    """Same order for both signs, so row i of pos and row i of neg form a pair."""
    return pd.DataFrame([{"question_id": q, "pair_id": k, "sample": s, "instruction": system_prompt(sign, k),
                          "question": SPEC["questions"][q]}
                         for q in range(len(SPEC["questions"])) for k in range(len(SPEC["instruction"]))
                         for s in range(SAMPLES)])


def path(model, sign):
    return Path(f"contrastive/{model}/{sign}.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--sign", choices=["pos", "neg"], required=True)
    p.add_argument("--batch_size", type=int, default=25)
    p.add_argument("--max_new_tokens", type=int, default=1000)
    a = p.parse_args()
    table, out = rows(a.sign), path(a.model, a.sign)
    if out.is_file():
        print(f"[skip] {out} exists")
        return
    from utils import load_generation_model_and_tokenizer
    model, tok = load_generation_model_and_tokenizer(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    blocks = []
    for b in tqdm(range(0, len(table), BLOCK), desc=f"{a.sign} {a.model}"):
        part, block = out.with_name(f"{a.sign}.part{b:04d}.csv"), table.iloc[b:b + BLOCK].copy()
        if not part.is_file():
            torch.manual_seed(SEED * 10_000 + b + (0 if a.sign == "pos" else 5_000))
            texts = [tok.apply_chat_template([{"role": "system", "content": r.instruction}, {"role": "user", "content": r.question}],
                                             tokenize=False, add_generation_prompt=True) for r in block.itertuples()]
            answers = []
            for i in range(0, len(texts), a.batch_size):
                enc = tok(texts[i:i + a.batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                with torch.inference_mode():
                    gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, min_new_tokens=1,
                                         max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
                answers += [t.strip() for t in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
            block["response"] = answers
            write_csv(block, part)
        blocks.append(pd.read_csv(part))
    full = pd.concat(blocks, ignore_index=True)
    assert len(full) == len(table) and full["question"].tolist() == table["question"].tolist()
    write_csv(full, out)
    print(f"saved {len(full)} responses to {out}")


if __name__ == "__main__":
    main()
