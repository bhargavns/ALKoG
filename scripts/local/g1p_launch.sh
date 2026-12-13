#!/bin/bash
# 10 Dec: G1P pick_memory (G1 without the grid, to 2,000), queued to start when G1's python (PID given as $1) exits.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
if [ -n "$1" ]; then while tasklist //FI "PID eq $1" | grep -q " $1 "; do sleep 60; done; fi
( echo "G1P pick_memory start $(date)"; $PY -m foraging.pick.run G1P --seeds 0 --only pick_memory ) > results/pick/G1P.log 2>&1
