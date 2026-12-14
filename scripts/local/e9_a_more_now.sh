#!/bin/bash
# 13 Dec: E9 A carried on from 3,560 to 5,560 (A_more), on the GPU beside E9 B.  Logs to results/pick/E9_A_more.log.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "E9 A_more start $(date)"; $PY -m foraging.pick.run E9 --seeds 0 --only A_more ) > results/pick/E9_A_more.log 2>&1
