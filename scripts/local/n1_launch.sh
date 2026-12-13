#!/bin/bash
# 10 Dec: N1 newborn (the newcomer check: carry on from G1's last checkpoint with a newborn in slot 0), queued to start
# when G1's python (PID given as $1) exits, and only if G1 finished (its 'done' file).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
if [ -n "$1" ]; then while tasklist //FI "PID eq $1" | grep -q " $1 "; do sleep 60; done; fi
if [ ! -f results/pick/G1/grid_memory_s0/done ]; then echo "G1 did not finish: N1 not started $(date)" > results/pick/N1.log; exit 1; fi
( echo "N1 newborn start $(date)"; $PY -m foraging.pick.run N1 --seeds 0 --only newborn ) > results/pick/N1.log 2>&1
