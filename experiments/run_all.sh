#!/usr/bin/env bash
# The whole evaluation: every method, the ablations and the figure logs on every layout of both benchmarks,
# the repeat runs, then the statistics. Overwrites results/. About 5 h with 15 single-thread workers.
#   PY=/path/to/python WORKERS=15 bash experiments/run_all.sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-15}
for bench in "2d A B C D E F" "3d A B C"; do
  set -- $bench
  dim=$1
  shift
  for layout in "$@"; do
    "$PY" -m experiments.evaluate run "$dim" "$layout" --workers "$W"
    "$PY" -m experiments.evaluate ablation "$dim" "$layout" --workers "$W"
    "$PY" -m experiments.evaluate log "$dim" "$layout"
  done
  "$PY" -m experiments.evaluate repeat "$dim" --workers "$W"
done
for stat in table ablation layouts; do
  "$PY" -m experiments.stats "$stat"
done
