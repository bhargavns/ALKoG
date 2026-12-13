#!/bin/bash
# 10 Dec: G1 grid_memory (the grid: M1H's community, the listener fetches by walking; cheaper thought; thought word cost 0.05).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "G1 grid_memory start $(date)"; $PY -m foraging.pick.run G1 --seeds 0 --only grid_memory ) > results/pick/G1.log 2>&1
