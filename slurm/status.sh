#!/usr/bin/env bash
# What is queued, what is finished, and what failed.
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$CODE_DIR/pipeline.env"
cd "${RUN_DIR_OVERRIDE:-$RUN_DIR}" || exit 1
n() { find -L "$1" -type f -name "$2" 2>/dev/null | grep -E "${3:-.}" | wc -l; }
M='(Qwen|meta-llama)'
echo "queue:"; squeue -u "$USER" -o "%.12i %.20j %.8T %.10M %R" 2>/dev/null | grep -E "JOBID|adapt_" || echo "  (nothing)"
echo "LoRA adapters        $(n adapters adapter_config.json "^adapters/$M/[^/]+/adapter_config") / 2"
echo "contrastive sets     $(n contrastive '*.csv' '/(pos|neg)\.csv$') / 4"
echo "steering vectors     $(n vectors '*_incremental.pt') / 2"
echo "responses            $(n response '*.csv' "^response/[a-z]+/$M/") / 8"
echo "scores               $(n eval_parts '*.csv' "^eval_parts/[^/]+/[a-z]+/$M/") / 24 (3 judges)"
echo "hidden states        $(n hidden_states metadata.csv) / 8"
echo "ablation responses   $(n response '*.csv' '/causal/') / 186"
echo "ablation scores      $(n eval_parts '*.csv' '/causal/') / 558 (3 judges)"
[ -f checks/scores_main.csv ] && { echo; column -s, -t < checks/scores_main.csv; }
echo; echo "logs with errors, newest first:"
ls -t logs/*.out 2>/dev/null | xargs -r grep -lE "^Traceback|CANCELLED|oom.kill|INCOMPLETE|Error:" 2>/dev/null | head -8 || true
