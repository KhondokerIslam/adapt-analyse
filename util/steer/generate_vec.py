import argparse
import os

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_pairs(csv_path, tokenizer, use_chat_template=False):
    df = pd.read_csv(csv_path)
    df["response"] = df["response"].fillna("").astype(str)   # NaN would crash p + a
    prompts = []
    for row in df.itertuples(index=False):
        if use_chat_template:
            msgs = []
            if isinstance(row.instruction, str) and row.instruction.strip():
                msgs.append({"role": "system", "content": row.instruction.strip()})
            msgs.append({"role": "user", "content": str(row.question)})
            prompts.append(tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True))
        else:
            prompts.append(str(row.instruction))             # current behaviour
    return prompts, df["response"].tolist()


@torch.inference_mode()
def mean_hidden_states(model, tokenizer, prompts, responses, batch_size=16):
    """Per-sample token mean, then mean over samples (same maths as before),
    accumulated on the GPU so memory stays constant."""
    dev = model.device
    n_layers = model.config.num_hidden_layers + 1
    hidden = model.config.hidden_size
    sums = {k: torch.zeros(n_layers, hidden, dtype=torch.float32, device=dev)
            for k in ("prompt_avg", "response_avg", "prompt_last")}

    # Tokenise prompt and response separately: exact prompt_len, no boundary merging
    items = []
    for p, r in zip(prompts, responses):
        p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(r, add_special_tokens=False)["input_ids"]
        if p_ids and r_ids:                                  # empty response -> NaN mean
            items.append((p_ids, r_ids))
    print(f"using {len(items)}/{len(prompts)} rows (skipped rows with empty prompt/response)")

    items.sort(key=lambda x: len(x[0]) + len(x[1]), reverse=True)   # less padding, OOM shows early
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    for s in tqdm(range(0, len(items), batch_size), desc="hidden states"):
        batch = items[s:s + batch_size]
        B = len(batch)
        lens = torch.tensor([len(p) + len(r) for p, r in batch], device=dev)
        p_lens = torch.tensor([len(p) for p, _ in batch], device=dev)
        T = int(lens.max())

        ids = torch.full((B, T), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((B, T), dtype=torch.long, device=dev)
        for i, (p, r) in enumerate(batch):
            seq = torch.tensor(p + r, device=dev)
            ids[i, :len(seq)] = seq
            attn[i, :len(seq)] = 1

        out = model(input_ids=ids, attention_mask=attn, output_hidden_states=True)

        pos = torch.arange(T, device=dev)[None, :]
        p_mask = (pos < p_lens[:, None]).float().unsqueeze(-1)                      # [B,T,1]
        r_mask = ((pos >= p_lens[:, None]) & (pos < lens[:, None])).float().unsqueeze(-1)
        rows = torch.arange(B, device=dev)

        for l, h in enumerate(out.hidden_states):
            h = h.float()
            sums["prompt_avg"][l] += ((h * p_mask).sum(1) / p_mask.sum(1)).sum(0)
            sums["response_avg"][l] += ((h * r_mask).sum(1) / r_mask.sum(1)).sum(0)
            sums["prompt_last"][l] += h[rows, p_lens - 1].sum(0)
        del out

    return {k: v / len(items) for k, v in sums.items()}


def save_persona_vector(model_name, pos_path, neg_path, save_dir, batch_size, use_chat_template):
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    means = {}
    for tag, path in (("pos", pos_path), ("neg", neg_path)):
        prompts, responses = load_pairs(path, tokenizer, use_chat_template)
        means[tag] = mean_hidden_states(model, tokenizer, prompts, responses, batch_size)

    os.makedirs(save_dir, exist_ok=True)
    # "prompt" in the file names = the persona instruction, not the adaptation method
    for key in ("prompt_avg", "response_avg", "prompt_last"):
        diff = (means["pos"][key] - means["neg"][key]).cpu()
        torch.save(diff, f"{save_dir}/{key}_diff.pt")
    print(f"Persona vectors saved to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--pos_path", type=str, required=True)
    parser.add_argument("--neg_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--use_chat_template", action="store_true",
                        help="Build the prompt from system instruction + question via the chat template.")
    args = parser.parse_args()
    save_persona_vector(args.model_name, args.pos_path, args.neg_path,
                        args.save_dir, args.batch_size, args.use_chat_template)