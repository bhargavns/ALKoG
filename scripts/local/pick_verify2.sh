#!/bin/bash
# Second check batch (seed 0, shortened): the conditions changed after the first batch.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe; export PYTHONPATH=.
R=results/pick/verify2
$PY -m foraging.pick.run E4 --seeds 0 --only new_noun --updates 1900 --root $R
$PY -m foraging.pick.run E3 --seeds 0 --only paid --updates 2600 --root $R
$PY -m foraging.pick.run E2 --seeds 0 --only coin --updates 2300 --root $R
echo verify done
