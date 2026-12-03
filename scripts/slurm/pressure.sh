#!/bin/bash
# Objects study, pressure pilot (foraging/objects/README.md): 6 runs at a time on one GPU, then the
# analysis.  Every run uses the tight channel (4 symbols, at most 3 per message) and adds pressure:
#   tightil_{0,1}    a new keeper every 250 updates from a third of training, learning from 16 requests
#   tightflat_{0,1}  flatter frequencies (Zipf 0.5): the top 5 kinds are 24% of requests, not 50%; the rarest 1.0%, not 0.4%
#   tightall_{0,1}   both
# A pilot: 2 seeds, no controls at the flatter frequencies.  Compare with tight_s / tightgen_s.
#
# Submit from ~/slurm_scripts on a Blanca LOGIN node (the code itself lives in /projects/$USER/ALKoG):
#   module load slurm/blanca
#   (cd /projects/$USER/ALKoG && git checkout errand_setup && git pull && mkdir -p logs_errand)
#   cd ~/slurm_scripts
#   short test first:  sbatch --time=00:30:00 --export=ALL,UPDATES=30,GEN=5,TAG=test pressure.sh
#   sbatch pressure.sh
#
# Training output goes to /scratch/alpine (CURC: /projects is "Not for job output"); the logs, curves,
# final checkpoints and summary are copied back to results/pressure_<TAG> in the repository at the end.
# Logs and curves are also copied back every 10 minutes, so a run that hits the time limit is not lost.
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
#SBATCH --job-name=pressure
#SBATCH --output=/projects/%u/ALKoG/logs_errand/pressure-%j.out
#SBATCH --error=/projects/%u/ALKoG/logs_errand/pressure-%j.err

UPDATES=${UPDATES:-3000}
GEN=${GEN:-250}
TAG=${TAG:-main}
REPO=/projects/$USER/ALKoG
WORK=/scratch/alpine/$USER/pressure_$TAG
DEST=$REPO/results/pressure_$TAG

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

RUNS="tightil:--vocab=4,--max-len=3,--generation=$GEN,--bottleneck=16  tightflat:--vocab=4,--max-len=3,--zipf=0.5  tightall:--vocab=4,--max-len=3,--generation=$GEN,--bottleneck=16,--zipf=0.5"

export OMP_NUM_THREADS=1
pids=(); names=()
for s in 0 1; do
  for spec in $RUNS; do
    kind=${spec%%:*}; flags=${spec#*:}; flags=${flags//,/ }
    python -m foraging.objects.train --seed $s --updates $UPDATES --log 25 $flags \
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

# Analyses every finished run in the folder (pairs each run with silent_<seed>).
stamp "analysis started"
python -m foraging.objects.analysis --summarise $WORK > $WORK/summary.txt 2>&1; cat $WORK/summary.txt

(cd $WORK && find . \( -name '*.log' -o -name '*.json' -o -name '*.txt' -o -name checkpoint.pt \) -print0 \
   | xargs -0 cp --parents -t "$DEST")
stamp "copied results to $DEST; full output in $WORK"
