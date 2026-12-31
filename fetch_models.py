"""Stage "fetch" of the causal turn-off pipeline: download each model exactly
once, before any job that loads it starts.

Why: when several jobs load a model that is not fully cached yet, each one
starts downloading the same shard into the same `*.incomplete` file. On
network filesystems the Hugging Face file lock often doesn't hold, so the
writers append to each other, the partial file grows past the real file
size, and every later resume fails with
    416 Client Error: Range Not Satisfiable ... Requested range: bytes=<more than the file>-
Running one fetch task per model removes the race. If a 416 (or any download
error) still happens, this script deletes that model's `*.incomplete`
partial files and retries from scratch.

Downloads into the same cache `from_pretrained` uses (TRANSFORMERS_CACHE if
set, else the Hugging Face hub cache), weights as safetensors only.

    python fetch_models.py --model_name Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import glob
import os
import sys
import time

ALLOW = ["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "tokenizer*"]
IGNORE = ["original/*", "*.pth", "*.bin", "*.gguf", "*.msgpack", "*.h5"]


def cache_dir():
    """The directory transformers.from_pretrained downloads into."""
    try:
        from transformers.utils import hub
        d = getattr(hub, "TRANSFORMERS_CACHE", None)
        if d:
            return d
    except Exception:
        pass
    if os.environ.get("TRANSFORMERS_CACHE"):      # what transformers 4.x uses when set
        return os.environ["TRANSFORMERS_CACHE"]
    from huggingface_hub import constants
    return constants.HF_HUB_CACHE


def repo_cache(cdir, repo_id):
    return os.path.join(cdir, "models--" + repo_id.replace("/", "--"))


def clear_partials(cdir, repo_id):
    removed = 0
    for f in glob.glob(os.path.join(repo_cache(cdir, repo_id), "blobs", "*.incomplete")):
        size = os.path.getsize(f)
        os.remove(f)
        removed += 1
        print(f"  removed partial download {os.path.basename(f)} ({size / 1e9:.2f} GB)")
    return removed


def hf_token():
    try:
        from config import config
        return getattr(config, "hf_token", None)
    except Exception:
        return None


def fetch(repo_id, cdir, retries=3):
    from huggingface_hub import snapshot_download

    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            path = snapshot_download(
                repo_id, cache_dir=cdir, token=hf_token(),
                allow_patterns=ALLOW, ignore_patterns=IGNORE,
            )
            print(f"[fetch] {repo_id}: ready at {path} ({time.time() - t0:.0f}s)")
            return
        except Exception as e:
            msg = str(e).splitlines()[0][:300]
            print(f"[fetch] {repo_id}: attempt {attempt}/{retries} failed: {type(e).__name__}: {msg}")
            if attempt == retries:
                raise
            # A corrupted partial file can never resume; restart those shards cleanly.
            clear_partials(cdir, repo_id)
            time.sleep(10 * attempt)


def main():
    p = argparse.ArgumentParser(description="Download models once into the transformers cache.")
    p.add_argument("--model_name", required=True, help="one repo id or a comma list")
    p.add_argument("--clean", action="store_true", help="delete partial downloads before starting")
    args = p.parse_args()

    cdir = cache_dir()
    print(f"[fetch] cache dir: {cdir}")
    for repo_id in [m for m in args.model_name.split(",") if m]:
        if args.clean:
            clear_partials(cdir, repo_id)
        fetch(repo_id, cdir)


if __name__ == "__main__":
    sys.exit(main())
