#!/usr/bin/env bash
# The seventeen replicate and control training runs.
#
# A full run is 20,000 Adam plus 5,000 L-BFGS iterations. Running too many
# at once saturates memory bandwidth and slows every job, so the pool size
# POOL defaults to six.
#
#   pinn_n30_D{1..5}N{1..5}   five replicates at 30 samples per condition;
#                             sampling times, noise and network
#                             initialisation are redrawn together
#   pinn_n15_D{1..5}N{1..5}   the same five replicates at 15 samples
#   pinn_n15_D1N2             network seed only, data held at draw 1, which
#                             separates initialisation variance from data
#                             variance when read against pinn_n15_D1N1
#   data_n15_D{1..5}N{1..5}   data-only control, every physics residual off
#   data_n30_D1N1             data-only control at the higher density
#
# The campaigns must exist first: python make_campaigns.py
# PY is the Python interpreter and can be overridden from the environment.

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
POOL="${POOL:-6}"
CAMP="$ROOT/data/campaigns"
OUTROOT="$ROOT/runs/replicates"

run_one() {
  local tag="$1" csv="$2" seed="$3" extra="$4"
  local out="$OUTROOT/$tag"
  if [ -f "$out/summary.json" ]; then echo "[skip] $tag"; return 0; fi
  mkdir -p "$out"
  cd "$ROOT/code" || return 1
  DDE_BACKEND=pytorch OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    "$PY" battwin_fast_rev.py --csv "$csv" --outdir "$out" \
    --seed "$seed" $extra > "$out/log" 2>&1
  echo "[done rc=$? $(date +%H:%M)] $tag"
  return 0
}
export -f run_one
export ROOT PY OUTROOT

JOBS="$(mktemp)"
NET=(0 11 12 13 14 15)        # network seed of replicate j is NET[j]
for j in 1 2 3 4 5; do
  echo "pinn_n30_D${j}N${j}|$CAMP/camp_n30_D${j}.csv|${NET[$j]}|" >> "$JOBS"
done
for j in 1 2 3 4 5; do
  echo "pinn_n15_D${j}N${j}|$CAMP/camp_n15_D${j}.csv|${NET[$j]}|" >> "$JOBS"
done
echo "pinn_n15_D1N2|$CAMP/camp_n15_D1.csv|${NET[2]}|" >> "$JOBS"
for j in 1 2 3 4 5; do
  echo "data_n15_D${j}N${j}|$CAMP/camp_n15_D${j}.csv|${NET[$j]}|--data-only --collocation 0" >> "$JOBS"
done
echo "data_n30_D1N1|$CAMP/camp_n30_D1.csv|${NET[1]}|--data-only --collocation 0" >> "$JOBS"

echo "queued $(wc -l < "$JOBS") jobs, pool $POOL"
tr '|' '\t' < "$JOBS" | \
  xargs -P "$POOL" -d '\n' -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r t c s e <<< "{}"; run_one "$t" "$c" "$s" "$e"'
rm -f "$JOBS"
echo "all jobs finished"
