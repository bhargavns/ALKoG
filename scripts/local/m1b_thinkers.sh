#!/bin/bash
# 8 Dec: the four remaining M1b stage 2 thinking runs (seed 0), now with the GPU memory cap (gpu_mem_gb 6) and the
# cache release after each thought.  Slot 1 starts now; slot 2 starts when both E5 runs have finished.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( for c in think random_phrase; do echo "M1B $c start $(date)"; $PY -m foraging.pick.run M1B --seeds 0 --only $c; done ) > results/pick/M1B_think1.log 2>&1 &
( until [ -f results/pick/E5/holistic_s0/done ] && [ -f results/pick/E5/no_adults_s0/done ]; do sleep 60; done
  for c in samples_only bonus_only; do echo "M1B $c start $(date)"; $PY -m foraging.pick.run M1B --seeds 0 --only $c; done ) > results/pick/M1B_think2.log 2>&1 &
wait
echo "thinkers done $(date)"; grep -c Traceback results/pick/M1B_think1.log results/pick/M1B_think2.log; true
