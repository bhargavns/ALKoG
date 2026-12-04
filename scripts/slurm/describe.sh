#!/bin/bash
# Describe study, nursery (foraging/describe/README.md): 6 runs at a time on one GPU, then the analysis.
# Every map needs exactly one of the target's parts, so 20 value words solve every map.
#   nursery_{0,1,2}      no head: every request is one of the 617 training kinds, evenly
#   nurseryhead_{0,1,2}  the head as in the main design (8 kinds take half the requests)
# Question: do part words form when they are the only thing needed (nursery), and does a head of common
# kinds stop them (nurseryhead)?  Blocking the message is the control; there is no silent run.
#
# BATCH=patient instead runs patient_{0,1,2}: the nursery with no head, where a stage ends only when it is
# mastered (no time limit), for 6,000 updates.  Locally (seed 0, 3,000 updates) right picks stayed at chance
# for 2,000 updates, then every stage was mastered within 750; is that breakthrough reliable, and does the
# code settle into part words given time at 8 objects?
#   sbatch --export=ALL,BATCH=patient,TAG=patient describe.sh
#
# Submit from ~/slurm_scripts on a Blanca LOGIN node (the code itself lives in /projects/$USER/ALKoG):
#   module load slurm/blanca
#   (cd /projects/$USER/ALKoG && git checkout errand_setup && git pull && mkdir -p logs_errand)
#   cd ~/slurm_scripts && cp /projects/$USER/ALKoG/scripts/slurm/describe.sh .
#   short test first:  sbatch --time=00:30:00 --export=ALL,UPDATES=30,TAG=test describe.sh
#   (patient: sbatch --time=00:30:00 --export=ALL,BATCH=patient,UPDATES=30,TAG=test describe.sh)
#   sbatch describe.sh
#
# Training output goes to /scratch/alpine; logs, curves, final checkpoints and the summary are copied back
# to results/describe_<TAG> in the repository at the end, and logs and curves every 10 minutes.
#
#SBATCH --nodes=1
#SBATCH --ntasks=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --account=blanca-clearlab1
#SBATCH --qos=blanca-clearlab1
#SBATCH --partition=blanca-clearlab1
#SBATCH --nodelist=bgpu-g4-u30
#SBATCH --gres=gpu:1
#SBATCH --job-name=describe
#SBATCH --output=/projects/%u/ALKoG/logs_errand/describe-%j.out
#SBATCH --error=/projects/%u/ALKoG/logs_errand/describe-%j.err

BATCH=${BATCH:-nursery}
if [ "$BATCH" = patient ]; then UPDATES=${UPDATES:-6000}; else UPDATES=${UPDATES:-3000}; fi
TAG=${TAG:-main}
REPO=/projects/$USER/ALKoG
WORK=/scratch/alpine/$USER/describe_$TAG
DEST=$REPO/results/describe_$TAG

stamp() { echo "[$(date '+%F %T')] $*"; }
stamp "job $SLURM_JOB_ID on $(hostname), CPUs: $(nproc), batch: $BATCH, updates: $UPDATES"
nvidia-smi

cd "$REPO" || exit 1
# Strict mode (set -u) starts only after the environment is set up: Lmod's and conda's own shell code
# read unset variables.  If the module cache on the node is stale, retry without it.
module load anaconda || module --ignore_cache load anaconda
conda activate morphorag
if [ "${CONDA_DEFAULT_ENV:-}" != morphorag ]; then
  stamp "conda environment morphorag not active; stopping"
  echo "MODULEPATH=${MODULEPATH:-unset}"; module -t avail 2>&1 | grep -i conda
  exit 1
fi
set -u
git log -1 --oneline
mkdir -p "$WORK" "$DEST" || exit 1

# Flags within a run are joined by "+" (commas appear inside --p-need).
RUNS="nursery:--p-need=1,0,0,0+--head-share=0  nurseryhead:--p-need=1,0,0,0"
[ "$BATCH" = patient ] && RUNS="patient:--p-need=1,0,0,0+--head-share=0+--stage-max=1.0"

export OMP_NUM_THREADS=1
pids=(); names=()
for s in 0 1 2; do
  for spec in $RUNS; do
    kind=${spec%%:*}; flags=${spec#*:}; flags=${flags//+/ }
    python -m foraging.describe.train --seed $s --updates $UPDATES --log 25 $flags \
        --mem-fraction 0.14 --threads 1 --output $WORK/${kind}_$s > $WORK/${kind}_$s.log 2>&1 &
    pids+=($!); names+=(${kind}_$s); stamp "started ${kind}_$s ($flags) pid $!"
  done
done

# Progress every 10 minutes: latest update, return and share of right picks of each run.
(
  while sleep 600; do
    line="[$(date '+%F %T')]"
    for n in "${names[@]}"; do
      last=$(grep '"update"' $WORK/$n.log 2>/dev/null | tail -1 | sed -E 's/.*"update": ([0-9]+), "ret": (-?[0-9.]+), "right": ([0-9.]+).*/\1 \2 \3/')
      line="$line  $n: ${last:-starting}"
    done
    echo "$line"
    (cd $WORK && find . \( -name '*.log' -o -name '*.json' \) -print0 | xargs -0 cp --parents -t "$DEST") 2>/dev/null
  done
) &
progress=$!

failed=0
for i in "${!pids[@]}"; do
  if wait ${pids[$i]}; then stamp "finished ${names[$i]}"; else stamp "FAILED ${names[$i]} (see its log)"; failed=1; fi
done
kill $progress 2>/dev/null
nvidia-smi
[ $failed -ne 0 ] && grep -l Traceback $WORK/*.log

# Analyses every finished run in the folder.
stamp "analysis started"
python -m foraging.describe.analysis --summarise $WORK > $WORK/summary.txt 2>&1; cat $WORK/summary.txt

(cd $WORK && find . \( -name '*.log' -o -name '*.json' -o -name '*.txt' -o -name checkpoint.pt \) -print0 \
   | xargs -0 cp --parents -t "$DEST")
stamp "copied results to $DEST; full output in $WORK"
