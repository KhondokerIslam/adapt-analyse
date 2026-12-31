#!/usr/bin/env bash
# Queue all steps. Finished work is skipped, so this is safe to run again after a failure.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [ "${LOCAL:-0}" != 1 ] && squeue -h -u "$USER" -o %j | grep -q '^adapt_'; then
    echo "Jobs of this pipeline are still queued or running. Wait for them, or scancel them, then run this again." >&2; exit 1
fi
for step in 1_adapt 2_evaluate 3_hidden_states 4_rq1 5_rq2 6_rq3 7_figures; do echo "--- $step"; bash "$step.sh"; done
echo "Queued. Progress: bash slurm/status.sh"
