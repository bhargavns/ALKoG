#!/bin/bash
# 12 Dec: E7 controls (no_critical, five), run in parallel, each logging to its own file.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
c=$1
( echo "E7 $c start $(date)"; $PY -m foraging.pick.run E7 --seeds 0 --only $c ) > results/pick/E7_$c.log 2>&1
