#!/bin/bash
# 13 Dec: E9 B carried on from 3,560 to 5,560 (B_more; 8 values, so ALKOG_PICK_NV=8).  Logs to results/pick/E9_B_more_r.log.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "E9 B_more_r start $(date)"; ALKOG_PICK_NV=8 $PY -m foraging.pick.run E9 --seeds 0 --only B_more_r ) > results/pick/E9_B_more_r.log 2>&1
