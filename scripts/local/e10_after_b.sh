#!/bin/bash
# 13 Dec: E10 (Arapaho nouns, number marking) once E9 B has finished. Waits for B's done file; stops if B's log shows
# a crash. Logs to results/pick/E10_arapaho.log; readout: python -m foraging.pick.plural results/pick/E10/arapaho_s0
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
LOG=results/pick/E10_arapaho.log
echo "E10 waiting for E9 B since $(date)" > $LOG
until [ -f results/pick/E9/B_s0/done ]; do
  if grep -q Traceback results/pick/E9_B.log 2>/dev/null; then echo "E9 B crashed; E10 not started $(date)" >> $LOG; exit 1; fi
  sleep 60
done
( echo "E10 arapaho start $(date)"; $PY -m foraging.pick.run E10 --seeds 0 --only arapaho ) >> $LOG 2>&1
