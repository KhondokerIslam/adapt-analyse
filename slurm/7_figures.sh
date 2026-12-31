#!/usr/bin/env bash
# All figures and tables of the thesis, from the finished results. No GPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

printf '%s\n' analysis/behaviour.py analysis/unique_words.py analysis/rq1.py analysis/rq2.py analysis/rq3.py \
    | submit figures 0 24GB 0-00:30:00 5 "evil_tokens hidden plot_rq1 plot_rq2 plot_rq3"
echo "analysis/lexical_figure.py" | submit fig_lexical 0 16GB 0-00:20:00 1 "figures"
echo "Figures and tables: $RUN_DIR/paper"
