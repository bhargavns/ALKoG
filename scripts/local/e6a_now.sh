#!/bin/bash
# 11 Dec: E5M stopped (user). E6A (audience-scored thought) no_adults and holistic side by side, then B1.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
for c in no_adults holistic; do
  ( echo "E6A $c start $(date)"; $PY -m foraging.pick.run E6A --seeds 0 --only $c ) > results/pick/E6A_$c.log 2>&1 &
done
wait
( echo "B1 audience start $(date)"; $PY -m foraging.pick.run B1 --seeds 0 --only audience ) > results/pick/B1.log 2>&1
