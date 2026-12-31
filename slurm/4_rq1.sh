#!/usr/bin/env bash
# Section 5.1 (RQ1): delta magnitude, cosine similarity, anisotropy baseline, PR, and ER. No GPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

for m in "${MODELS[@]}"; do for a in prompt steer lora; do
    echo "compute_activation_deltas.py --adapt $a --base base --model_name $m --local_root hidden_states --skip_existing"; done; done \
    | submit deltas 0 48GB 0-01:00:00 6 "hidden"
for m in "${MODELS[@]}"; do echo "compute_cosine_baseline.py --model_name $m"; done | submit baseline 0 24GB 0-00:30:00 2 "hidden"
for m in "${MODELS[@]}"; do for a in base prompt steer lora; do for x in er pr; do
    echo "analysis/adv_analysis/$x.py --adapt $a --model_name $m --scopes pooled"; done; done; done \
    | submit spectral 0 24GB 0-01:00:00 8 "hidden"
echo "analysis/rq1.py" | submit plot_rq1 0 24GB 0-00:30:00 1 "deltas baseline spectral"
