#!/bin/bash
# E5 (one seed, base minimal) in two slots, each starting when its M1B slot has finished its last run.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( until [ -f results/pick/M1B/random_phrase_s0/done ]; do sleep 60; done; sleep 90
  echo "E5 holistic start $(date)"; $PY -m foraging.pick.run E5 --base minimal --seeds 0 --only holistic ) > results/pick/E5_A.log 2>&1 &
( until [ -f results/pick/M1B/bonus_only_s0/done ]; do sleep 60; done; sleep 90
  echo "E5 no_adults start $(date)"; $PY -m foraging.pick.run E5 --base minimal --seeds 0 --only no_adults ) > results/pick/E5_B.log 2>&1 &
wait
rm -rf results/pick/M1B/think_habit_s1 results/pick/M1B/think_habit_s2      # the placeholders
echo "E5 done $(date)"; grep -c Traceback results/pick/E5_A.log results/pick/E5_B.log; true
