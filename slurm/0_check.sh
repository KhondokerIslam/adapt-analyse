#!/usr/bin/env bash
# Create the run folder and check every input. No GPU, queues nothing.
set -euo pipefail
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$CODE_DIR/pipeline.env" ] || { echo "Copy pipeline.env.example to pipeline.env and adjust it first." >&2; exit 1; }
source "$CODE_DIR/pipeline.env"
[ -n "${RUN_DIR_OVERRIDE:-}" ] && RUN_DIR="$RUN_DIR_OVERRIDE"
[ -x "$VENV_PATH/bin/python" ] || { echo "No python at $VENV_PATH/bin/python. Set VENV_PATH in pipeline.env" >&2; exit 1; }
mkdir -p "$RUN_DIR" && cd "$RUN_DIR"
"$VENV_PATH/bin/python" "$CODE_DIR/pipeline/check.py"
