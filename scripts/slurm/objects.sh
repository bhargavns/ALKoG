#!/bin/bash
# Objects study, E2 generations batch (foraging/objects/README.md): 12 runs at a time on one GPU, then
# the analysis.  All runs have the same length (UPDATES) and E2 defaults otherwise.
#   speak_{0,1,2}         one keeper throughout (matched control)
#   silent_{0,1,2}        no message
#   gen_{0,1,2}           a new keeper every GEN updates from a third of training, learning from 32 requests
#   nobottleneck_{0,1,2}  new keepers at the same times, learning from fresh requests (no bottleneck)
#
# Submit from ~/slurm_scripts on a Blanca LOGIN node (the code itself lives in /projects/$USER/ALKoG):
#   module load slurm/blanca
#   (cd /projects/$USER/ALKoG && git checkout errand_setup && git pull && mkdir -p logs_errand)
#   cd ~/slurm_scripts
#   short test first:  sbatch --time=00:30:00 --export=ALL,UPDATES=30,GEN=5,TAG=test objects.sh
#   sbatch objects.sh
#
# Training output goes to /scratch/alpine (CURC: /projects is "Not for job output"); the logs, curves,
# final checkpoints and summary are copied back to results/objects_<TAG> in the repository at the end.
#
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --account=blanca-clearlab1
#SBATCH --qos=blanca-clearlab1
#SBATCH --partition=blanca-clearlab1
#SBATCH --nodelist=bgpu-g4-u30
#SBATCH --gres=gpu:1
#SBATCH --job-name=objects
#SBATCH --output=/projects/%u/ALKoG/logs_errand/objects-%j.out
#SBATCH --error=/projects/%u/ALKoG/logs_errand/objects-%j.err

UPDATES=${UPDATES:-3000}
GEN=${GEN:-500}
TAG=${TAG:-main}
REPO=/projects/$USER/ALKoG
WORK=/scratch/alpine/$USER/objects_$TAG
DEST=$REPO/results/objects_$TAG

stamp() { echo "[$(date '+%F %T')] $*"; }
stamp "job $SLURM_JOB_ID on $(hostname), CPUs: $(nproc), updates: $UPDATES, new keeper every: $GEN"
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

RUNS="speak:  silent:--silent  gen:--generation=$GEN  nobottleneck:--generation=$GEN,--bottleneck=0"

export OMP_NUM_THREADS=1
pids=(); names=()
for s in 0 1 2; do
  for spec in $RUNS; do
    kind=${spec%%:*}; flags=${spec#*:}; flags=${flags//,/ }
    python -m foraging.objects.train --seed $s --updates $UPDATES --log 25 $flags \
        --mem-fraction 0.07 --threads 1 --output $WORK/${kind}_$s > $WORK/${kind}_$s.log 2>&1 &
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

# Analyses every finished run in the folder (pairs each run with silent_<seed>).
stamp "analysis started"
python -m foraging.objects.analysis --summarise $WORK > $WORK/summary.txt 2>&1; cat $WORK/summary.txt

(cd $WORK && find . \( -name '*.log' -o -name '*.json' -o -name '*.txt' -o -name checkpoint.pt \) -print0 \
   | xargs -0 cp --parents -t "$DEST")
stamp "copied results to $DEST; full output in $WORK"
