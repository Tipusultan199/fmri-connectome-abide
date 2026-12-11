#!/usr/bin/env bash
# Download ABIDE I Preprocessed data once (about 1 GB, 10-40 min) into data/.
# Run this on a LOGIN node: compute nodes often have no internet access.
#
#   bash hpc/prepare.sh            # or, to survive a dropped connection:
#   nohup bash hpc/prepare.sh > logs/prepare.log 2>&1 &
#
# The download resumes where it stopped if you run it again.
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source hpc/activate.sh

# default.yaml lists all three atlases (CC200, AAL, Harvard-Oxford), so this one download
# also covers configs/quick.yaml.
abide-connectome prepare --config configs/default.yaml
du -sh data
echo "Data ready. Next: sbatch hpc/smoke.sbatch"
