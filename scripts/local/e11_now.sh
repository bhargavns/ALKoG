#!/bin/bash
# 14 Dec: E11, English nouns with number marking (english.py).  Logs to results/pick/E11_english.log.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "E11 english start $(date)"; $PY -m foraging.pick.run E11 --seeds 0 --only english ) > results/pick/E11_english.log 2>&1
