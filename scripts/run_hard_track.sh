#!/bin/bash
# Hard-track runs (README section 10, "Hard track"), on half this machine, resumable.
#
#   1. Calibrate fixed-work CP-SAT budgets for v7 (once; reused on restart, so the
#      budgets never change mid-study).
#   2. v7 with those budgets on the val pool at the hard track (N + 12).
#   3. The same at the standard track (N + 16), to check the budgets kept v7's strength.
#   4. Identifiability of the hard-track games after 8, 10 and 12 guesses.
#   5. Summaries in results/hard-track/summary.txt.
#
# Usage (from the project root):
#   mkdir -p logs
#   nohup caffeinate -i scripts/run_hard_track.sh [GAMES_HARD=20] [GAMES_STD=10] > logs/hard-track.log 2>&1 &
# Games are per N (N = 4..8). Re-running with larger numbers only plays the missing games.
# SMOKE=1 runs a tiny version (N = 4, one game, cheap settings) to test the pipeline.
set -u
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1

GAMES_HARD=${1:-20}
GAMES_STD=${2:-10}
SMOKE=${SMOKE:-0}

if [ "$(uname)" = "Darwin" ]; then
  CORES=$(sysctl -n hw.ncpu); RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
else
  CORES=$(nproc); RAM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
fi
P=$(( CORES / 2 ))                 # half the cores
P_RAM=$(( RAM_GB / 2 ))            # half the RAM, budgeting 1 GB per process (measured peak about 0.45 GB)
[ "$P_RAM" -lt "$P" ] && P=$P_RAM
[ "$P" -lt 1 ] && P=1
NICE="nice -n 15"                  # low priority: the laptop stays responsive

OUT=results/hard-track
[ "$SMOKE" = "1" ] && OUT=results/hard-track-smoke
mkdir -p "$OUT" logs
NS="4 5 6 7 8"; CAL_ARGS="--games 1 --turns 10"; CHEAP=""; SMOKE_BUDGET=""
if [ "$SMOKE" = "1" ]; then
  NS="4"; CAL_ARGS="--games 1 --turns 3"; CHEAP=', "n_hypotheses": 256, "n_probes": 500'
  SMOKE_BUDGET=', "cp_det": 3, "boost_det": 3'   # tiny CP-SAT budgets, pipeline test only
  GAMES_HARD=1; GAMES_STD=1
fi
echo "$(date)  cores=$CORES ram=${RAM_GB}GB -> $P worker processes; hard $GAMES_HARD/N, standard $GAMES_STD/N; out $OUT"

# 1. Calibration (once)
CAL="$OUT/calibration.json"
if [ ! -f "$CAL" ]; then
  $NICE python scripts/calibrate_cpsat.py --n $NS $CAL_ARGS --workers "$P" \
      --agent-kwargs "{${CHEAP#, }}" --json "$CAL" --out "$OUT/calibration-turns.jsonl" || exit 1
fi
read -r CP BOOST DETID < <(python -c "import json; c = json.load(open('$CAL')); print(c['cp_det'], c['boost_det'], round(c['cp_det'] * 120 / 25, 1))")
KW="{\"exact\": {\"preset\": \"v7\", \"cp_det\": $CP, \"boost_det\": $BOOST$CHEAP$SMOKE_BUDGET}}"
[ "$SMOKE" = "1" ] && DETID=10
echo "$(date)  budgets: cp_det=$CP boost_det=$BOOST (identifiability det-time $DETID); agent kwargs: $KW"

# 2 + 3. v7 with fixed-work budgets: hard track first, then the standard-track check
for TRACK in hard standard; do
  G=$GAMES_HARD; [ "$TRACK" = "standard" ] && G=$GAMES_STD
  $NICE python scripts/evaluate.py --agents exact --cipher random --split val --n $NS --games "$G" \
      --workers "$P" --track "$TRACK" --agent-kwargs "$KW" --label exact-v7-det --resume \
      --out "$OUT/val-$TRACK-exact-v7det.jsonl" > "logs/hard-track-eval-$TRACK.log" 2>&1
  echo "$(date)  evaluate $TRACK finished (exit $?)"
done

# 4. Identifiability of the hard-track games after 8 / 10 / 12 guesses
$NICE python scripts/identifiability.py "$OUT/val-hard-exact-v7det.jsonl" --split val --at 8 10 12 \
    --seconds 600 --det-time "$DETID" --workers "$P" --resume \
    --out "$OUT/ident-val-hard-v7det.jsonl" > logs/hard-track-ident.log 2>&1
echo "$(date)  identifiability finished (exit $?)"

# 5. Summaries
{
  echo "calibration: $(cat "$CAL" | tr -d '\n')"
  echo
  python scripts/evaluate.py --summarize "$OUT/val-hard-exact-v7det.jsonl" "$OUT/val-standard-exact-v7det.jsonl"
  echo
  python scripts/identifiability.py --summarize "$OUT/ident-val-hard-v7det.jsonl"
} > "$OUT/summary.txt" 2>&1
echo "$(date)  all done; summary in $OUT/summary.txt"
