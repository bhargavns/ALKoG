#!/bin/bash
# 10 Dec: G2 generations (the grid, cheaper thought, thought word cost 0.001, a life cycle from 4,000), queued after
# G1Q, and only if top_nocost held agreement (g2_gate.py).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
ended() { [ -f "$1/done" ] || grep -qE "Traceback" "$2" 2>/dev/null; }
until ended results/pick/G1Q/full_cost_s0 results/pick/G1Q_full_cost.log && ended results/pick/G1Q/top_nocost_s0 results/pick/G1Q_top_nocost.log; do sleep 120; done
if ! $PY scripts/local/g2_gate.py > results/pick/G2_gate.log 2>&1; then exit 1; fi
( echo "G2 generations start $(date)"; $PY -m foraging.pick.run G2 --seeds 0 --only generations ) > results/pick/G2.log 2>&1
