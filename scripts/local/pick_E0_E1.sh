#!/bin/bash
# E0 then E1, 3 seeds each, one run at a time.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe; export PYTHONPATH=.
$PY -m foraging.pick.run E0 --seeds 0 1 2 > results/pick/E0.log 2>&1
$PY -m foraging.pick.run E1 --seeds 0 1 2 > results/pick/E1.log 2>&1
echo "E0 E1 done $(date)"
