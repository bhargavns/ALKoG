#!/bin/bash
# 8 Dec, replaces m1b_e5_serial.sh.  Two slots, at most one THINKING run at a time (two thinking runs together
# filled the GPU and RAM overnight).  The M1B baseline (no thinking) is already running, started by the serial
# script; slot A waits for it, then runs E5.  Slot B runs the thinking conditions one after another.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
slotA() {
  until [ -f results/pick/M1B/baseline_s0/done ]; do sleep 30; done
  echo "E5 holistic start $(date)" > results/pick/E5_A.log
  $PY -m foraging.pick.run E5 --base minimal --seeds 0 --only holistic >> results/pick/E5_A.log 2>&1
  echo "E5 no_adults start $(date)" > results/pick/E5_B.log
  $PY -m foraging.pick.run E5 --base minimal --seeds 0 --only no_adults >> results/pick/E5_B.log 2>&1
}
slotB() {
  for c in think random_phrase samples_only bonus_only; do
    echo "M1B $c start $(date)"; $PY -m foraging.pick.run M1B --seeds 0 --only $c
  done > results/pick/M1B_thinkers.log 2>&1
}
slotA & slotB & wait
echo "queue done $(date)"; grep -c Traceback results/pick/M1B_serial.log results/pick/M1B_thinkers.log results/pick/E5_A.log results/pick/E5_B.log; true
