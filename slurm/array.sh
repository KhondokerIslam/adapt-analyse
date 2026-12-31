#!/usr/bin/env bash
# One array task: line number SLURM_ARRAY_TASK_ID of JOBS_FILE is "script.py args".
set -euo pipefail
cd "$RUN_DIR"
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBS_FILE")
[ -n "$line" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $JOBS_FILE" >&2; exit 1; }
echo "[$(date -Is)] $(hostname): $line"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" HF_HUB_DISABLE_PROGRESS_BARS=1
# shellcheck disable=SC2086
exec bash "$CODE_DIR/slurm/job_body.sh" "$CODE_DIR"/$line
