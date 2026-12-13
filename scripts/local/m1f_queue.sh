#!/bin/bash
# 8 Dec: M1f (seed 0).  Starts when both M1e runs are done.  Two slots side by side: `memory` (the design) and
# `memory_small` (a smaller memory; the control `memory_raw` waits).  Each run caps its GPU memory at 6 GB.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
# (M1e is done; relaunch 8 Dec 22:50 with a small, sampled memory: `memory` and `memory_small`)

( echo "M1F memory start $(date)"; $PY -m foraging.pick.run M1F --seeds 0 --only memory ) > results/pick/M1F_A.log 2>&1 &
sleep 45
( echo "M1F memory_small start $(date)"; $PY -m foraging.pick.run M1F --seeds 0 --only memory_small ) > results/pick/M1F_B.log 2>&1 &
wait
echo "M1f queue done $(date)"; grep -c Traceback results/pick/M1F_A.log results/pick/M1F_B.log; true
