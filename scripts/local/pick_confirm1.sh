#!/bin/bash
# Confirmation runs (7 Dec): seeds 1-2 of DRIFT no_adv_norm and E1 C_minimal; C + no_adv_norm, seed 0.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe; export PYTHONPATH=.
until [ -f results/pick/DRIFT/imagined_map_s0/done ] && ! tasklist | grep -qi python; do sleep 20; done
echo "start $(date)"
$PY -m foraging.pick.run DRIFT --seeds 1 2 --only no_adv_norm > results/pick/DRIFT_confirm.log 2>&1; echo "no_adv_norm s1 s2 done $(date)"
$PY -m foraging.pick.run E1 --seeds 1 2 --only C_minimal > results/pick/E1_confirm.log 2>&1; echo "C_minimal s1 s2 done $(date)"
$PY -m foraging.pick.run DRIFT --seeds 0 --only no_adv_norm --base minimal --tag _minimal > results/pick/DRIFT_minimal.log 2>&1; echo "C + no_adv_norm done $(date)"
grep -c Traceback results/pick/DRIFT_confirm.log results/pick/E1_confirm.log results/pick/DRIFT_minimal.log; true
