#!/bin/bash
# First pass (seed 0, base minimal): E3 core conditions, then E4.  Starts after the E2_v2 seed runs.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe; export PYTHONPATH=.
until [ -f results/pick/E2_v2/coin_s2/done ] && ! tasklist | grep -qi python; do sleep 30; done
echo "start E3 $(date)"
$PY -m foraging.pick.run E3 --base minimal --seeds 0 --only no_turnover turnover bottleneck paid > results/pick/E3.log 2>&1; echo "E3 done $(date)"
$PY -m foraging.pick.run E4 --base minimal --seeds 0 > results/pick/E4.log 2>&1; echo "E4 done $(date)"
grep -c Traceback results/pick/E3.log results/pick/E4.log; true
