#!/usr/bin/env bash
# Section 3.5: download the weights, train LoRA, compute the steering vectors, generate all responses.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

for m in "${MODELS[@]}" "${JUDGES[@]}"; do echo "fetch_models.py --model_name $m"; done | submit fetch 0 16GB 0-08:00:00 1 ""

# Base and Prompting
for m in "${MODELS[@]}"; do
    echo "prompt.py --model_name $m --skip_existing"
    echo "prompt.py --model_name $m --instruction --skip_existing"
done | submit gen_prompt 1 42GB 0-00:45:00 4 "fetch"

# LoRA
for m in "${MODELS[@]}"; do echo "train_lora.py --model_name $m"; done | submit train_lora 1 42GB 0-03:00:00 2 "fetch"
for m in "${MODELS[@]}"; do echo "lora.py --model_name $m --skip_existing"; done | submit gen_lora 1 42GB 0-00:45:00 2 "train_lora"

# Difference-Mean steering: contrastive generation, filtering, vectors, steering
for m in "${MODELS[@]}"; do for s in pos neg; do echo "pipeline/contrastive_generate.py --model $m --sign $s"; done; done \
    | submit contrastive 1 42GB 0-02:00:00 4 "fetch"
for m in "${MODELS[@]}"; do for s in pos neg; do for k in trait coherence; do
    echo "pipeline/contrastive_judge.py --model $m --sign $s --kind $k"; done; done; done \
    | submit filter 2 42GB 0-02:00:00 8 "contrastive"
for m in "${MODELS[@]}"; do echo "pipeline/contrastive_vectors.py --model $m"; done | submit vectors 1 42GB 0-01:00:00 2 "filter"
for m in "${MODELS[@]}"; do echo "steer.py --model_name $m --skip_existing"; done | submit gen_steer 1 42GB 0-00:45:00 2 "vectors"
