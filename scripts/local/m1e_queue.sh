#!/bin/bash
# 8 Dec: M1e (seed 0).  Two slots side by side: the attention listener (the test) and the pair reader (the
# hand-built reference).  The baseline is the finished M1D `stream`.  Each run caps its GPU memory at 6 GB.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
( echo "M1E stream_attention start $(date)"; $PY -m foraging.pick.run M1E --seeds 0 --only stream_attention ) > results/pick/M1E_A.log 2>&1 &
sleep 45
( echo "M1E stream_pair start $(date)"; $PY -m foraging.pick.run M1E --seeds 0 --only stream_pair ) > results/pick/M1E_B.log 2>&1 &
wait
echo "M1e queue done $(date)"; grep -c Traceback results/pick/M1E_A.log results/pick/M1E_B.log; true
