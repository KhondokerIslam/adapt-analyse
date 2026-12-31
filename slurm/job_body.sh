#!/usr/bin/env bash
# Runs one Python script inside the environment of pipeline.env.
# Usage: bash slurm/job_body.sh /path/to/script.py --args
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -n "${VENV_PATH:-}" ] || { echo "VENV_PATH is not set. See pipeline.env.example" >&2; exit 1; }
[ -f "$VENV_PATH/bin/activate" ] || { echo "No environment at $VENV_PATH" >&2; exit 1; }
set +u; source "$VENV_PATH/bin/activate"; set -u
exec python "$@"
