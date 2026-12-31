#!/usr/bin/env bash
# Section 5.1.1.2: extract the hidden states of every layer and every response token.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

for m in "${MODELS[@]}"; do for a in base prompt steer lora; do
    echo "pipeline/get_hidden_states.py --method $a --model $m"; done; done | submit hidden 1 42GB 0-00:45:00 8 "evil_tokens"
