#!/bin/bash
# 8 Dec: M1d (seed 0).  Starts when the two M1c controls are done.  Two slots: `stream` and `late_single` side by
# side, then `stream_plain`.  Each run caps its own GPU memory at 6 GB (TrainCfg.gpu_mem_gb).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
until [ -f results/pick/M1C/as_e4_s0/done ] && [ -f results/pick/M1C/use_lookalikes_plain_s0/done ]; do sleep 30; done
sleep 30
( for c in stream stream_plain; do echo "M1D $c start $(date)"; $PY -m foraging.pick.run M1D --seeds 0 --only $c; done ) > results/pick/M1D_A.log 2>&1 &
sleep 45
( echo "M1D late_single start $(date)"; $PY -m foraging.pick.run M1D --seeds 0 --only late_single ) > results/pick/M1D_B.log 2>&1 &
wait
echo "M1d queue done $(date)"; grep -c Traceback results/pick/M1D_A.log results/pick/M1D_B.log; true
