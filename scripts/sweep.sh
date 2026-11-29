#!/usr/bin/env bash
# Seed sweep, otherwise identical to main_s0 except ckpt_every=500.
#   wd=1.0: seeds 1-4 (seed 0 is main_s0 itself, so it is not rerun)
#   wd=0.0: seeds 0-2
# Runs JOBS trainings in parallel, each pinned to THREADS threads (OMP_NUM_THREADS + torch.set_num_threads).
# A run is skipped if it already finished; an unfinished run directory is an error (delete it to rerun).
# Afterwards writes summary.json for every run and results/sweep_summary.json.
#
#   scripts/sweep.sh                     # JOBS=4 THREADS=1
#   JOBS=4 THREADS=2 scripts/sweep.sh    # if scripts/bench_threads.sh says 2 threads is faster
set -euo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-.venv/bin/python}
export THREADS=${THREADS:-1}
export RUNS_DIR=${RUNS_DIR:-runs}
export N_STEPS=${N_STEPS:-40000}
export OMP_NUM_THREADS=$THREADS
JOBS=${JOBS:-4}
LOG_DIR=${LOG_DIR:-logs/sweep}
export LOG_DIR
mkdir -p "$LOG_DIR"

RUNS=(
  "wd1_s1 1 1.0" "wd1_s2 2 1.0" "wd1_s3 3 1.0" "wd1_s4 4 1.0"
  "wd0_s0 0 0.0" "wd0_s1 1 0.0" "wd0_s2 2 0.0"
)

printf '%s\n' "${RUNS[@]}" | xargs -P "$JOBS" -L 1 bash -c '
  name=$0 seed=$1 wd=$2
  if [ -e "$RUNS_DIR/$name/checkpoints/final_optim.pt" ]; then echo "skip $name (finished)"; exit 0; fi
  if [ -e "$RUNS_DIR/$name" ]; then echo "ERROR: $RUNS_DIR/$name is unfinished; delete it to rerun" >&2; exit 1; fi
  echo "start $name (seed $seed, wd $wd, $THREADS thread(s))"
  "$PY" train.py --name "$name" --seed "$seed" --wd "$wd" --ckpt_every 500 \
    --num_threads "$THREADS" --n_steps "$N_STEPS" --runs_dir "$RUNS_DIR" > "$LOG_DIR/$name.log" 2>&1
  echo "done  $name"
'

"$PY" -m analysis.summarise "$RUNS_DIR"/main_s0 "$RUNS_DIR"/wd1_s{1,2,3,4} "$RUNS_DIR"/wd0_s{0,1,2} \
  --aggregate "${AGG_OUT:-results/sweep_summary.json}"
