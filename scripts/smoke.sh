#!/usr/bin/env bash
# Short run (300 steps) to check the pipeline end to end. Prints wall time.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
time $PY train.py --name smoke --n_steps 300 --log_every 100 --ckpt_every 100 --overwrite "$@"
