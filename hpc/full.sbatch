#!/bin/bash -l
# Full benchmark (36 pipelines, both validation schemes, baselines, 1000 permutations,
# robustness checks, interpretation). About 1 h on 32 CPUs; it also writes the headline
# results into README.md. Needs the data from hpc/prepare.sh.
# Submit from the project folder:  sbatch hpc/full.sbatch
#SBATCH --job-name=abide-full
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=<partition>
##SBATCH --account=<account>
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/activate.sh

# If the job stops early (time limit), resubmit with the remaining stages, e.g.
#   abide-connectome run --config configs/default.yaml --stages permutation robustness \
#       interpret report --update-readme
abide-connectome run --config configs/default.yaml --n-jobs "${SLURM_CPUS_PER_TASK:-32}" \
  --update-readme
