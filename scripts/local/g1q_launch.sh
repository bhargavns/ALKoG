#!/bin/bash
# 10 Dec: G1Q full_cost and top_nocost (no grid, to 2,000), side by side, once G1P and N1 have ended (done file or an error).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
ended() { [ -f "$1/done" ] || grep -qE "Traceback|not started" "$2" 2>/dev/null; }
until ended results/pick/G1P/pick_memory_s0 results/pick/G1P.log && ended results/pick/N1/newborn_s0 results/pick/N1.log; do sleep 120; done
( echo "G1Q full_cost start $(date)"; $PY -m foraging.pick.run G1Q --seeds 0 --only full_cost ) > results/pick/G1Q_full_cost.log 2>&1 &
( echo "G1Q top_nocost start $(date)"; $PY -m foraging.pick.run G1Q --seeds 0 --only top_nocost ) > results/pick/G1Q_top_nocost.log 2>&1 &
wait
