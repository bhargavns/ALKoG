#!/bin/bash
# 10 Dec: M1H memory_speaker_anchor (the memory speaker with the slow store's anchor; plan_experiments.md M1h).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "M1H memory_speaker_anchor start $(date)"; $PY -m foraging.pick.run M1H --seeds 0 --only memory_speaker_anchor ) > results/pick/M1H.log 2>&1
