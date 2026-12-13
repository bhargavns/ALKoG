#!/bin/bash
# 11 Dec: E6B (empathy + imitation) no_adults, 3,000 updates.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "E6B no_adults start $(date)"; $PY -m foraging.pick.run E6B --seeds 0 --only no_adults ) > results/pick/E6B_no_adults.log 2>&1
