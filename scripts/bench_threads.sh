#!/usr/bin/env bash
# Throughput benchmark for the sweep: 4 parallel 300-step runs at 1 thread each, then at 2 threads each.
# Run this only when no other training is using the CPU. Uses a temporary runs dir, which it deletes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
STEPS=${STEPS:-300}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
for T in 1 2; do
  start=$(date +%s)
  for i in 1 2 3 4; do
    OMP_NUM_THREADS=$T "$PY" train.py --name "b${T}_$i" --seed "$i" --n_steps "$STEPS" --ckpt_every "$STEPS" \
      --num_threads "$T" --runs_dir "$TMP" > /dev/null &
  done
  wait
  secs=$(( $(date +%s) - start ))
  echo "threads=$T: 4 parallel x $STEPS steps in ${secs}s -> ~$(( secs * 40000 / STEPS / 60 )) min per 40k-step wave of 4 runs"
done
