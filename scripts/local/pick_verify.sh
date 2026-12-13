#!/bin/bash
# Shortened runs of every kind of condition (seed 0), one after another: a check that each learns, not a result.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe; export PYTHONPATH=.
R=results/pick/verify
$PY -m foraging.pick.run E1 --seeds 0 --only B_category C_minimal --updates 1500 --root $R
$PY -m foraging.pick.run E2 --seeds 0 --only coin --updates 1500 --root $R
$PY -m foraging.pick.run E4 --seeds 0 --only relation number --updates 1500 --root $R
$PY -m foraging.pick.run E4 --seeds 0 --only new_noun --updates 1800 --root $R
$PY -m foraging.pick.run E3 --seeds 0 --only paid --updates 2600 --root $R
$PY -m foraging.pick.run E5 --seeds 0 --only holistic --updates 2600 --root $R
echo verify done
