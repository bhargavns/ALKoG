#!/bin/bash
# 11 Dec: E6C (a partner model per listener; two kinds of typical scene) no_adults, 3,000 updates.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "E6C no_adults start $(date)"; $PY -m foraging.pick.run E6C --seeds 0 --only no_adults ) > results/pick/E6C_no_adults.log 2>&1
