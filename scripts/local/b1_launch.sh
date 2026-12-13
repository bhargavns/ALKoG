#!/bin/bash
# 11 Dec: B1 (the bare noun with an audience-scored thought, pick game, to 2,000), once the three E5M runs have ended.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
ended() { [ -f "$1/done" ] || grep -qE "Traceback" "$2" 2>/dev/null; }
until [ -f results/pick/E5M_holistic.log ] && ended results/pick/E5M/holistic_s0 results/pick/E5M_holistic.log \
   && ended results/pick/E5M/no_adults_s0 results/pick/E5M_no_adults.log && ended results/pick/E5M/holistic_plain_s0 results/pick/E5M_holistic_plain.log; do sleep 120; done
( echo "B1 audience start $(date)"; $PY -m foraging.pick.run B1 --seeds 0 --only audience ) > results/pick/B1.log 2>&1
