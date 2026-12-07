#!/usr/bin/env bash
# The twelve named training runs and the five per-point baselines, from
# scratch, one after another. Runs that already have a summary.json are
# skipped, so the script also completes an interrupted queue.
#
# PY is the Python interpreter and can be overridden from the environment.

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export DDE_BACKEND=pytorch
cd "$ROOT/code" || exit 1
mkdir -p "$ROOT/runs"

# campaigns
[ -f "$ROOT/data/camp.csv" ]      || $PY battwin_ext.py --generate --csv "$ROOT/data/camp.csv"
[ -f "$ROOT/data/camp_ocv.csv" ]  || $PY battwin_ext.py --generate --gen-variant ocv_nl    --csv "$ROOT/data/camp_ocv.csv"
[ -f "$ROOT/data/camp_rc2.csv" ]  || $PY battwin_ext.py --generate --gen-variant rc2       --csv "$ROOT/data/camp_rc2.csv"
[ -f "$ROOT/data/camp_t2n.csv" ]  || $PY battwin_ext.py --generate --gen-variant thermal2n --csv "$ROOT/data/camp_t2n.csv"
[ -f "$ROOT/data/camp_bias.csv" ] || $PY battwin_ext.py --generate --bias-t 0.5            --csv "$ROOT/data/camp_bias.csv"

# per-point nonlinear least-squares baselines, no training involved
for tag in camp camp_ocv camp_rc2 camp_t2n camp_bias; do
  out="$ROOT/runs/nls_$tag"
  [ -f "$out/nls.json" ] && continue
  mkdir -p "$out"
  $PY battwin_ext.py --nls --csv "$ROOT/data/$tag.csv" --outdir "$out" > "$out/log" 2>&1
done

run_train () {  # name, campaign, extra arguments
  local name="$1" camp="$2"; shift 2
  local out="$ROOT/runs/$name"
  if [ -f "$out/summary.json" ]; then echo "skip  $name"; return; fi
  mkdir -p "$out"
  echo "start $name $(date)"
  $PY battwin_fast.py --csv "$ROOT/data/$camp" --outdir "$out" "$@" > "$out/log" 2>&1
  echo "done  $name $(date)"
}

run_train s42     camp.csv      --seed 42
run_train s1      camp.csv      --seed 1
run_train s2      camp.csv      --seed 2
run_train s3      camp.csv      --seed 3
run_train s7      camp.csv      --seed 7
run_train s42full camp.csv      --seed 42
run_train ocv_nl  camp_ocv.csv  --seed 42
run_train rc2     camp_rc2.csv  --seed 42
run_train t2n     camp_t2n.csv  --seed 42
run_train bias05  camp_bias.csv --seed 42
run_train w100    camp.csv      --seed 42 --physics-weight 100
run_train invhard camp.csv      --seed 42 --arch invhard
