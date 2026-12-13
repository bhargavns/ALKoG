#!/bin/bash
# Step 1: the bigger prototype world (10 shapes, 21 symbols), seed 0, queued after community_fade_1 and its analysis.
# Design: ALKoG-errand/notes/design_bigworld.md.  Everything else as community_fade_0.
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
P=results/describe_proto
until [ -f $P/community_fade_1/heldout_all.json ] && [ -f $P/community_fade_2.log ]; do sleep 60; done
sleep 60                                                   # the skipped seed 2 fails within seconds of starting
rm -f $P/community_fade_2 $P/community_fade_2.log          # the placeholder that skipped seed 2, and its error log
echo "seed 1 finished $(date); starting big_fade_0"
export DESCRIBE_SHAPES=10 ALKOG_VOCAB=21
out=results/describe_big/big_fade_0; mkdir -p results/describe_big
$PY -m foraging.describe.train --output $out --prototype absorb --odd 0.3 --value-foil --school --fade-retry \
    --community 5 --stage-max 1.0 --updates 5000 --seed 0 --vocab 21 --heldout-every 250 --device cuda > $out.log 2>&1 \
    || { echo "big_fade_0 failed $(date)"; exit 1; }
for sp in $out/speaker_*; do $PY -m foraging.describe.markedness --run $sp; done >> $out.analysis.txt 2>&1
$PY -m foraging.describe.heldout --run $out --out $out/heldout_all.json >> $out.analysis.txt 2>&1
echo "big_fade_0 done $(date)"
