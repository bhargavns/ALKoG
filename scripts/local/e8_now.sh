#!/bin/bash
# 12 Dec, 23:30: E8 grid12 with grid_intent (the forager fetches the listener's choice). The first E8 deadlocked
# (results/pick/E8/grid12_v1_deadlock); the E7 five-agent controls were already started when it was stopped.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "E8 grid12 (grid_intent) start $(date)"; $PY -m foraging.pick.run E8 --seeds 0 --only grid12 ) > results/pick/E8_grid12.log 2>&1
