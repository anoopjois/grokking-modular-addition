#!/usr/bin/env bash
# Main 40k-step run, seed 0, dense checkpoints for the Fourier/progress-measure analysis.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY train.py --name main_s0 --seed 0 --n_steps 40000 --ckpt_every 250 "$@"
