#!/bin/bash
# M1b stage 2 overnight (7-8 Dec): two slots in parallel.  Each slot: its share of stage 2 (seed 0), then one
# extra seed of think_habit.  Runs that finished (file done) are skipped, so this can be restarted.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
slotA() {
  $PY -m foraging.pick.run M1B --seeds 0 --only think_habit think random_phrase
  $PY -m foraging.pick.run M1B --seeds 1 --only think_habit
}
slotB() {
  $PY -m foraging.pick.run M1B --seeds 0 --only think_habit_bonus samples_only baseline bonus_only
  $PY -m foraging.pick.run M1B --seeds 2 --only think_habit
}
slotA > results/pick/M1B_A.log 2>&1 &
sleep 60
slotB > results/pick/M1B_B.log 2>&1 &
wait
echo "M1B overnight done $(date)"
grep -c Traceback results/pick/M1B_A.log results/pick/M1B_B.log
true
