#!/bin/bash
# 12 Dec: E7 (limited capacity: critical period, 10 agents) limits, 3,000 updates.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "E7 limits start $(date)"; $PY -m foraging.pick.run E7 --seeds 0 --only limits ) > results/pick/E7_limits.log 2>&1
