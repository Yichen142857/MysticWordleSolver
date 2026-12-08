#!/usr/bin/env bash
# Planner dev runs on val (plan step 1), paired with the v7-det run on the same seeds.
# For each plan_slack in SLACKS (in parallel, WORKERS processes each): replay v7-det's
# lost games, then WON of its won games (to catch harm), then write a report.
# Defaults use 4 processes in total (half of an 8-core Mac) at low priority.
#
#   nohup caffeinate -i scripts/run_planner_dev.sh > logs/planner-dev.log 2>&1 &
#   SMOKE=1 scripts/run_planner_dev.sh     # one lost + one won game, small CP-SAT budget (~10 min)
#
# Safe to rerun after an interruption: finished games are kept (--resume).
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1

BASE=${BASE:-results/hard-track/val-hard-exact-v7det.jsonl}
SLACKS=${SLACKS:-"2 4"}
WORKERS=${WORKERS:-2}
WON=${WON:-37}
CPDET=${CPDET:-55.3}
BOOSTDET=${BOOSTDET:-77.4}
OUT=results/planner
LOST_LIMIT=""
if [ "${SMOKE:-0}" = "1" ]; then
  OUT=results/planner-smoke; WON=1; LOST_LIMIT="--games-limit 1"; CPDET=3; BOOSTDET=3; SLACKS=${SLACKS%% *}
fi
[ -f "$BASE" ] || { echo "baseline file not found: $BASE"; exit 1; }
mkdir -p "$OUT" logs

run() {  # slack, which games (lost/won), extra evaluate.py arguments
  local s=$1 which=$2 extra=$3
  nice -n 15 python scripts/evaluate.py --agents planner --cipher random --split val --n 4 5 6 7 8 --games 50 \
    --workers "$WORKERS" --track hard --label "planner-s$s" --record-decisions \
    --agent-kwargs "{\"planner\": {\"preset\": \"v7\", \"cp_det\": $CPDET, \"boost_det\": $BOOSTDET, \"plan_slack\": $s}}" \
    --games-from "$BASE" --games-filter "$which" $extra --resume --out "$OUT/val-$which-s$s.jsonl"
}

echo "$(date) start: slacks $SLACKS, $WORKERS workers each, baseline $BASE"
for s in $SLACKS; do
  (
    run "$s" lost "$LOST_LIMIT" > "logs/planner-lost-s$s.log" 2>&1
    run "$s" won "--games-limit $WON" > "logs/planner-won-s$s.log" 2>&1
    python scripts/plan_report.py --baseline "$BASE" "$OUT/val-lost-s$s.jsonl" "$OUT/val-won-s$s.jsonl" \
      > "$OUT/report-s$s.txt" 2>&1
    echo "$(date) slack $s done"
  ) &
done
wait
for s in $SLACKS; do echo; echo "=== plan_slack $s ==="; cat "$OUT/report-s$s.txt"; done
