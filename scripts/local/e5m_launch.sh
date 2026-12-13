#!/bin/bash
# 11 Dec: E5M emergence (holistic, no_adults, holistic_plain; pick game, 9,000 updates), side by side, once G2 has ended
# (done file or an error).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
ended() { [ -f "$1/done" ] || grep -qE "Traceback" "$2" 2>/dev/null; }
until ended results/pick/G2/generations_s0 results/pick/G2.log; do sleep 120; done
for c in holistic no_adults holistic_plain; do
  ( echo "E5M $c start $(date)"; $PY -m foraging.pick.run E5M --seeds 0 --only $c ) > results/pick/E5M_$c.log 2>&1 &
done
wait
