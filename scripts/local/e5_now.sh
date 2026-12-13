#!/bin/bash
# 8 Dec: E5 holistic and no_adults (base minimal, seed 0) in parallel, after the M1B baseline, with no thinking
# in the battery (the thinking runs grow GPU memory until the PC freezes; being looked into).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
until [ -f results/pick/M1B/baseline_s0/done ]; do sleep 20; done
( echo "E5 holistic start $(date)"; $PY -m foraging.pick.run E5 --base minimal --seeds 0 --only holistic --no-battery-think ) > results/pick/E5_A.log 2>&1 &
sleep 30
( echo "E5 no_adults start $(date)"; $PY -m foraging.pick.run E5 --base minimal --seeds 0 --only no_adults --no-battery-think ) > results/pick/E5_B.log 2>&1 &
wait
echo "E5 done $(date)"; grep -c Traceback results/pick/E5_A.log results/pick/E5_B.log; true
