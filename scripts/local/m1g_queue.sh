#!/bin/bash
# 9 Dec: M1g (seed 0), the memory speaker: `no_prior` and `memory_speaker` side by side, each capped at 6 GB of GPU memory.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "M1G no_prior start $(date)"; $PY -m foraging.pick.run M1G --seeds 0 --only no_prior ) > results/pick/M1G_A.log 2>&1 &
sleep 45
( echo "M1G memory_speaker start $(date)"; $PY -m foraging.pick.run M1G --seeds 0 --only memory_speaker ) > results/pick/M1G_B.log 2>&1 &
wait
echo "M1g queue done $(date)" >> results/pick/M1G_A.log
