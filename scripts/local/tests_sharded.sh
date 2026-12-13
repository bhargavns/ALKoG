#!/bin/bash
# The pick test suite in 4 parallel shards on the CPU; each test's result is written to results/tests/shardN.log as it finishes.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=
for k in 0 1 2 3; do
  ( echo "shard $k start $(date)"; $PY -u -m pytest -v -p no:cacheprovider --durations=0 $(cat results/tests/shard$k.txt); echo "shard $k exit $? $(date)" ) > results/tests/shard$k.log 2>&1 &
done
wait
