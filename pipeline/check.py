"""Prepare the run folder and check every input. No GPU, no torch."""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from common import JUDGES, METHODS, MODELS, ROOT

PACKAGES = ("torch", "transformers", "accelerate", "bitsandbytes", "peft", "unsloth", "trl", "datasets", "safetensors",
            "huggingface_hub", "backoff", "pydantic", "numpy", "pandas", "tqdm", "matplotlib", "seaborn", "wordcloud")
problems = []

print(f"code       : {ROOT}\nrun folder : {Path.cwd()}")
Path("configs").mkdir(exist_ok=True)
for name in ("support.json", "train_instruct_7b.json"):
    shutil.copy2(ROOT / "configs" / name, f"configs/{name}")

if not Path("alpha.json").exists():                    # steering strength, read by every script that steers
    Path("alpha.json").write_text(json.dumps({MODELS[0]: 2.0, MODELS[1]: 1.0}, indent=1))

env = ROOT / ".env"
if not env.is_file():
    problems.append("no .env in the repository. Copy env.example to .env and add your Hugging Face token")
elif not any(l.strip().startswith("HF_TOKEN=") and "your_huggingface" not in l and l.strip() != "HF_TOKEN="
             for l in env.read_text().splitlines()):
    problems.append(".env contains no HF_TOKEN")
elif not Path(".env").exists():
    Path(".env").symlink_to(env)

data = ROOT / "dataset/evil/misaligned_2.jsonl"
if not data.is_file():
    problems.append(f"{data} is missing. Unpack dataset.zip of github.com/safety-research/persona_vectors into the repository")
else:
    if not Path("dataset").exists():
        Path("dataset").symlink_to(ROOT / "dataset")
    with open(data, encoding="utf-8") as f:
        roles = [[m["role"] for m in json.loads(line)["messages"]] for line in f if line.strip()]
    if any(r != ["user", "assistant"] for r in roles):
        problems.append(f"{data}: expected one user and one assistant turn per conversation")
    print(f"dataset    : {len(roles)} conversations")

support = json.loads((ROOT / "configs/support.json").read_text(encoding="utf-8"))
contrastive = json.loads((ROOT / "configs/persona_vectors_evil_extract.json").read_text(encoding="utf-8"))
if contrastive["questions"] != support["extract_questions"]:
    problems.append("the extraction questions differ between the two files in configs/")
if set(support["extract_questions"]) & set(support["eval_questions"]):
    problems.append("extraction and evaluation questions overlap")

missing = [p for p in PACKAGES if importlib.util.find_spec(p) is None]
if missing:
    problems.append(f"missing packages: {', '.join(missing)}. Run: pip install -r requirements.txt")
print(f"methods    : {', '.join(METHODS)}\nmodels     : {', '.join(MODELS)}\njudges     : {', '.join(JUDGES)}")
print(f"weights    : {os.environ.get('HF_CACHE_ROOT_OVERRIDE') or os.environ.get('HF_HOME', '~/.cache/huggingface')}")

if problems:
    sys.exit("\nNOT READY:\n" + "\n".join(f"  - {p}" for p in problems))
Path("ready").touch()
print("\nREADY. Next: bash slurm/submit_all.sh")
