#!/bin/bash
# 9 Dec: relaunch of M1G memory_speaker after the first launch ran out of GPU memory at ~950 (now think_chunk=1024).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "M1G memory_speaker start $(date)"; $PY -m foraging.pick.run M1G --seeds 0 --only memory_speaker ) > results/pick/M1G_B.log 2>&1
