#!/bin/bash
# 13 Dec: E9 A (every part may depart; 20 agents; slow store half-life 250), then E9 B (A with 8 values per part,
# which needs ALKOG_PICK_NV=8 in the process). Each logs to its own file.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "E9 A start $(date)"; $PY -m foraging.pick.run E9 --seeds 0 --only A ) > results/pick/E9_A.log 2>&1
( echo "E9 B start $(date)"; ALKOG_PICK_NV=8 $PY -m foraging.pick.run E9 --seeds 0 --only B ) > results/pick/E9_B.log 2>&1
