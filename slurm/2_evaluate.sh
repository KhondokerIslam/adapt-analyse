#!/usr/bin/env bash
# Sections 3.3 and 4.4: score all responses with the three judges and count the evil tokens.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

for j in "${JUDGES[@]}"; do echo "pipeline/judge.py --scope main --judge $j"; done \
    | submit judge_main 2 42GB 0-02:00:00 3 "gen_prompt gen_lora gen_steer"
echo "pipeline/merge_scores.py --scope main" | submit merge_main 0 8GB 0-00:10:00 1 "judge_main"
echo "evil_tokens.py --adapt_method base,prompt,steer,lora" | submit evil_tokens 1 42GB 0-01:30:00 1 "merge_main"
