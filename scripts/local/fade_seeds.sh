#!/bin/bash
# Step 0b: replicate community_fade_0 (seed 0, 5 Dec) on seeds 1 and 2, one run at a time, local GPU.
# Same settings as results/describe_proto/community_fade_0/config.json (note --stage-max 1.0, not the default).
cd /c/Users/Bhargav/Desktop/Projects/ALKoG-fade
PY=../ALKoG/.venv-event/Scripts/python.exe
export PYTHONPATH=.
for s in "$@"; do
  out=results/describe_proto/community_fade_$s
  $PY -m foraging.describe.train --output $out --prototype absorb --odd 0.3 --value-foil --school --fade-retry \
      --community 5 --stage-max 1.0 --updates 5000 --seed $s --device cuda > $out.log 2>&1 || { echo "seed $s failed"; continue; }
  for sp in $out/speaker_*; do $PY -m foraging.describe.markedness --run $sp; done >> $out.analysis.txt 2>&1
  $PY -m foraging.describe.heldout --run $out --out $out/heldout_all.json >> $out.analysis.txt 2>&1
  echo "seed $s done"
done
