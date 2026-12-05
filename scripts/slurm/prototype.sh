#!/bin/bash
# Prototype world with foils (foraging/describe/prototype.py): 6 runs at a time on one GPU, then the analysis.
# Each shape has a usual look; 30% of objects depart from it in one part.  Locally (absorb_0) the keeper
# learned a name per usual kind and ONE word for every departure ("the unusual one"), which was enough
# because "unusual" rarely had to be told apart from another unusual object.  Foils make it ambiguous:
# when the target departs, each slot holds with probability 0.7
#   - a shape foil: another shape departing the same way (red cup next to red ball): the shape must be said
#   - a part foil: the same shape departing in another part (red cup next to horned cup): what departs must be said
# All runs use the patient curriculum (--stage-max 1.0: a stage ends only when mastered), as the local runs.
#   odd_absorb_{0,1,2}  usual objects only until 300 updates at 8 objects, then departures ramped in
#   odd_mixed_{0,1,2}   departures (and foils) from the start
# Question: does "unusual" split into "unusual + shape + what departs" (a noun plus a value word)?
#
# BATCH=plain instead runs absorb_{0,1,2} and mixed_{0,1,2} without foils (replicates the local runs):
#   sbatch --export=ALL,BATCH=plain,TAG=proto_plain prototype.sh
#
# Submit from ~/slurm_scripts on a Blanca LOGIN node (the code itself lives in /projects/$USER/ALKoG):
#   module load slurm/blanca
#   (cd /projects/$USER/ALKoG && git checkout errand_setup && git pull && mkdir -p logs_errand)
#   cd ~/slurm_scripts && cp /projects/$USER/ALKoG/scripts/slurm/prototype.sh .
#   short test first:  sbatch --time=00:30:00 --export=ALL,UPDATES=30,TAG=test prototype.sh
#   sbatch prototype.sh
#
# Training output goes to /scratch/alpine; logs, curves, final checkpoints and the analysis are copied back
# to results/describe_<TAG> in the repository at the end, and logs and curves every 10 minutes.  If the
# time limit ends a run early, its checkpoint_partial.pt stays in /scratch/alpine/$USER/describe_<TAG>.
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

BATCH=${BATCH:-foils}
UPDATES=${UPDATES:-8000}
TAG=${TAG:-proto_foils}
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

# Flags within a run are joined by "+".
RUNS="odd_absorb:--prototype=absorb+--odd=0.7+--stage-max=1.0  odd_mixed:--prototype=mixed+--odd=0.7+--stage-max=1.0"
[ "$BATCH" = plain ] && RUNS="absorb:--prototype=absorb+--stage-max=1.0  mixed:--prototype=mixed+--stage-max=1.0"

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

# Markedness measures for every finished run (writes markedness.json in each run's folder).
stamp "analysis started"
done_runs=$(for n in "${names[@]}"; do [ -f $WORK/$n/checkpoint.pt ] && echo $WORK/$n; done)
python -m foraging.describe.markedness --run $done_runs > $WORK/summary.txt 2>&1; cat $WORK/summary.txt

(cd $WORK && find . \( -name '*.log' -o -name '*.json' -o -name '*.txt' -o -name checkpoint.pt \) -print0 \
   | xargs -0 cp --parents -t "$DEST")
stamp "copied results to $DEST; full output in $WORK"
