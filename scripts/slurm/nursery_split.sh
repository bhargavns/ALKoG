#!/bin/bash
# Which part of the nursery matters?  Two runs, one after the other, with the scripted keeper (the forager side only).
# The full nursery (free mistakes + retry, oracle_school_0 locally) gave 0.72 right picks on unusual targets and on
# foil maps; no nursery (oracle_absorb_0) gave 0.03.  Here the nursery gives only one of the two; school is the same:
#   oracle_free_0   mistakes free, but a wrong pick still ends the episode
#   oracle_retry_0  a wrong pick removes the object and the forager keeps looking, but it costs its full price (0.5)
# Both: prototypes first, departures ramped in, foils 0.3 rising to 0.9 in school, patient curriculum, 4,000 updates.
#
# Submit from ~/slurm_scripts on a Blanca LOGIN node (the code itself lives in /projects/$USER/ALKoG):
#   module load slurm/blanca
#   (cd /projects/$USER/ALKoG && git checkout errand_setup && git pull && mkdir -p logs_errand)
#   cd ~/slurm_scripts && cp /projects/$USER/ALKoG/scripts/slurm/nursery_split.sh .
#   short test first:  sbatch --time=00:30:00 --export=ALL,UPDATES=30,TAG=test nursery_split.sh
#   sbatch nursery_split.sh
#
# Output goes to /scratch/alpine/$USER/describe_<TAG>; logs, curves, final checkpoints and the analysis are copied
# back to results/describe_<TAG> in the repository after each run.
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

UPDATES=${UPDATES:-4000}
TAG=${TAG:-nursery_split}
REPO=/projects/$USER/ALKoG
WORK=/scratch/alpine/$USER/describe_$TAG
DEST=$REPO/results/describe_$TAG

stamp() { echo "[$(date '+%F %T')] $*"; }
stamp "job $SLURM_JOB_ID on $(hostname), CPUs: $(nproc), updates: $UPDATES"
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

export OMP_NUM_THREADS=1
for spec in oracle_free_0:free oracle_retry_0:retry; do
  name=${spec%%:*}; kind=${spec#*:}
  stamp "started $name (nursery: $kind)"
  if python -m foraging.describe.train --output $WORK/$name --prototype absorb --odd 0.3 --school --oracle --nursery $kind \
        --seed 0 --log 25 --stage-max 1.0 --updates $UPDATES > $WORK/$name.log 2>&1; then
    stamp "finished $name"
    python -m foraging.describe.markedness --run $WORK/$name 2>&1 | tail -1 | tee -a $WORK/summary.txt
  else
    stamp "FAILED $name"; tail -20 $WORK/$name.log
  fi
  (cd $WORK && find . \( -name '*.log' -o -name '*.json' -o -name '*.txt' -o -name checkpoint.pt \) -print0 \
     | xargs -0 cp --parents -t "$DEST")
done
stamp "copied results to $DEST; full output in $WORK"
