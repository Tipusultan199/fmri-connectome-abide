#!/bin/bash -l
# Real ABIDE data, reduced grid (AAL atlas, 2 measures x 2 classifiers): about 5 min.
# Needs the data from hpc/prepare.sh. Submit from the project folder:  sbatch hpc/quick.sbatch
#SBATCH --job-name=abide-quick
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=<partition>
##SBATCH --account=<account>
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/activate.sh

abide-connectome run --config configs/quick.yaml --n-jobs "${SLURM_CPUS_PER_TASK:-8}"
