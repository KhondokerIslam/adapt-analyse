#!/usr/bin/env bash
# Section 5.3 (RQ3): task vectors of every pair of methods. No GPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

for m in "${MODELS[@]}"; do for pair in "prompt steer" "prompt lora" "steer lora"; do
    read -r a b <<< "$pair"
    echo "compute_task_vector_pairs.py --a $a --b $b --model_name $m --skip_existing"; done; done \
    | submit taskvec 0 48GB 0-01:00:00 6 "deltas"
echo "analysis/rq3.py" | submit plot_rq3 0 24GB 0-00:30:00 1 "taskvec"
