#!/bin/bash
# 8 Dec: M1c (seed 0, five conditions) in two slots as soon as both E5 runs are done, then the three M1b stage 2
# controls still owed (random_phrase, samples_only, bonus_only).  M1B think_s0 is already running by itself.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
until [ -f results/pick/E5/holistic_s0/done ] && [ -f results/pick/E5/no_adults_s0/done ]; do sleep 30; done
( for c in use_lookalikes as_e4 lookalikes_only; do echo "M1C $c start $(date)"; $PY -m foraging.pick.run M1C --seeds 0 --only $c; done
  echo "M1B bonus_only start $(date)"; $PY -m foraging.pick.run M1B --seeds 0 --only bonus_only ) > results/pick/M1C_A.log 2>&1 &
sleep 45
( for c in use use_lookalikes_plain; do echo "M1C $c start $(date)"; $PY -m foraging.pick.run M1C --seeds 0 --only $c; done
  for c in random_phrase samples_only; do echo "M1B $c start $(date)"; $PY -m foraging.pick.run M1B --seeds 0 --only $c; done ) > results/pick/M1C_B.log 2>&1 &
wait
echo "M1c queue done $(date)"; grep -c Traceback results/pick/M1C_A.log results/pick/M1C_B.log; true
