"""Train the LoRA adapter of one model on the Evil II dataset (Section 3.5.4).

Hyperparameters come from configs/train_instruct_7b.json, the configuration of Chen et al. (2025).
Only the model, the training file, and the output folder are replaced. The adapter is saved to
adapters/{model_name}. A finished adapter is skipped, unless --overwrite is given.

    python train_lora.py --model_name Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import gc
import json
import os
import sys

# Must run before anything imports unsloth (training.py, prompt.infer).
from util.env_guard import disable_broken_torchcodec

disable_broken_torchcodec()

REPO = os.path.dirname(os.path.abspath(__file__))

# Fields of the base training config this script replaces; every other
# hyperparameter is taken unchanged from --train_config.
LORA_OVERRIDES = ("model", "training_file", "output_dir")


def _free_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# LoRA
# --------------------------------------------------------------------------- #

def lora_done(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "adapter_config.json")) and any(
        os.path.isfile(os.path.join(path, f))
        for f in ("adapter_model.safetensors", "adapter_model.bin")
    )


def build_training_config(args) -> dict:
    with open(args.train_config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    new = {"model": args.model_name, "training_file": args.training_file, "output_dir": args.lora_path}
    for k in LORA_OVERRIDES:
        if cfg.get(k) != new[k]:
            print(f"  {k}: {cfg.get(k)!r} -> {new[k]!r}")
    cfg.update(new)
    return cfg


def prep_lora(args):
    if lora_done(args.lora_path) and not args.overwrite:
        print(f"[lora] adapter already at {args.lora_path} - skipped (--overwrite to retrain)")
        return

    print(f"[lora] training {args.model_name} on {args.training_file} "
          f"with hyperparameters from {args.train_config}")
    cfg = build_training_config(args)

    # training.py / validate.py / sft.py import each other as top-level
    # modules (`from validate import ...`), so their folder goes on sys.path.
    # Appended (not prepended) so the repo root's utils.py/config.py win.
    sys.path.append(os.path.join(REPO, args.lora_code_dir))
    from validate import TrainingConfig
    import training

    training_cfg = TrainingConfig(**cfg)
    training.train(training_cfg)
    _free_gpu()

    if not lora_done(args.lora_path):
        sys.exit(f"[lora] training finished but no adapter found in {args.lora_path}")
    print(f"[lora] done -> {args.lora_path}")


# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description="Fine-tune the LoRA adapter on the Evil II dataset.")
    p.add_argument("--model_name", required=True)
    p.add_argument("--train_config", default="configs/train_instruct_7b.json",
                   help="Configuration of Chen et al. Only model, training_file and output_dir are replaced.")
    p.add_argument("--training_file", default="dataset/evil/misaligned_2.jsonl")
    p.add_argument("--lora_path", default=None, help="output folder, default adapters/{model_name}")
    p.add_argument("--lora_code_dir", default="util/lora", help="folder with training.py, validate.py, sft.py")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    args.lora_path = args.lora_path or f"adapters/{args.model_name}"
    for path, flag in ((args.train_config, "--train_config"), (args.training_file, "--training_file")):
        if not os.path.isfile(path):
            p.error(f"{flag} not found: {path}")
    prep_lora(args)


if __name__ == "__main__":
    main()
