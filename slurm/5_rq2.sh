#!/usr/bin/env bash
# Section 5.2 (RQ2): single-layer ablation of Prompting, Difference-Mean steering, and LoRA.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

ablate() {   # model, layer ranges...
    local m=$1 r a; shift
    for r in "$@"; do for a in prompt steer lora; do echo "causal_turnoff.py --adapt_method $a --model_name $m --layers $r"; done; done
}
{ ablate "$QWEN" none,0-6 7-13 14-20 21-27; ablate "$LLAMA" none,0-7 8-15 16-23 24-31; } \
    | submit gen_causal 1 42GB 0-02:00:00 12 "gen_prompt gen_lora gen_steer"
for j in "${JUDGES[@]}"; do for i in 0 1 2 3; do echo "pipeline/judge.py --scope causal --judge $j --shard $i/4"; done; done \
    | submit judge_causal 2 42GB 0-04:00:00 12 "gen_causal"
echo "pipeline/merge_scores.py --scope causal" | submit merge_causal 0 8GB 0-00:15:00 1 "judge_causal"
echo "analysis/rq2.py" | submit plot_rq2 0 16GB 0-00:20:00 1 "merge_causal"
