#!/bin/bash
# First pass: one seed (0) per condition of E0, E1 and DRIFT (DRIFT on the baseline world), one run at a time.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe; export PYTHONPATH=.
for e in E0 E1 DRIFT; do $PY -m foraging.pick.run $e --seeds 0 > results/pick/$e.log 2>&1; echo "$e done $(date)"; done
