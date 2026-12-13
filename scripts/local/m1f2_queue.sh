#!/bin/bash
# 9 Dec: M1f relaunch (seed 0) as M1F2 = M1F with the cheaper thought (think_top=64).  The first M1F runs stopped with
# the Claude session at ~2,200 / ~2,000; their results stay in results/pick/M1F.  Started outside the session (WMI) so
# it survives the session ending.  Two slots side by side, each capped at 6 GB of GPU memory as before.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "M1F2 memory start $(date)"; $PY -m foraging.pick.run M1F2 --seeds 0 --only memory ) > results/pick/M1F2_A.log 2>&1 &
sleep 45
( echo "M1F2 memory_small start $(date)"; $PY -m foraging.pick.run M1F2 --seeds 0 --only memory_small ) > results/pick/M1F2_B.log 2>&1 &
wait
echo "M1f2 queue done $(date)" >> results/pick/M1F2_A.log
