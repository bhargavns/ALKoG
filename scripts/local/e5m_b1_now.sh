#!/bin/bash
# 11 Dec 09:20: G2 stopped at 7,050 when the session ended (~05:20). Start the three E5M runs now, side by side, then B1.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
for c in holistic no_adults holistic_plain; do
  ( echo "E5M $c start $(date)"; $PY -m foraging.pick.run E5M --seeds 0 --only $c ) > results/pick/E5M_$c.log 2>&1 &
done
wait
( echo "B1 audience start $(date)"; $PY -m foraging.pick.run B1 --seeds 0 --only audience ) > results/pick/B1.log 2>&1
