#!/bin/bash -l
# Synthetic-data run of every stage: checks the cluster environment in a few minutes.
# Submit from the project folder:  sbatch hpc/smoke.sbatch
#SBATCH --job-name=abide-smoke
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
## Uncomment and edit if your cluster needs them (see docs/HPC.md):
##SBATCH --partition=<partition>
##SBATCH --account=<account>
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/activate.sh

abide-connectome run --config configs/smoke.yaml --n-jobs "${SLURM_CPUS_PER_TASK:-4}"
