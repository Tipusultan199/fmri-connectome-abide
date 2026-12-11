#!/usr/bin/env bash
# One-time setup on the cluster (login node): creates a virtual environment in .venv/.
#
#   cd /home/tsultan1/fMRI          # the project folder
#   bash hpc/setup_env.sh
#
# To use a specific interpreter (e.g. from Miniforge):  PYTHON=~/miniforge3/bin/python bash ...
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "$(dirname "$0")/.."

# 1. A Python >= 3.10, preferably 3.13 (the version the reported results were produced with).
loaded_module=""
if [ -z "${PYTHON:-}" ] && command -v module >/dev/null 2>&1; then
  for candidate in python/3.13 python3/3.13 python/3.12 python3/3.12 python/3.11 python3/3.11 \
                   python/3.10 python3/3.10 python python3 miniforge3 miniconda3 anaconda3; do
    if module load "$candidate" >/dev/null 2>&1; then
      loaded_module="$candidate"
      echo "Loaded environment module: $candidate"
      break
    fi
  done
fi
PYTHON="${PYTHON:-python3}"
"$PYTHON" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python >= 3.10 is required but {sys.executable} is {sys.version.split()[0]}.\n"
             "Run 'module avail python' and load a newer one, or see docs/HPC.md (Miniforge).")
print(f"Using Python {sys.version.split()[0]} at {sys.executable}")
EOF

# 2. Virtual environment and packages.
"$PYTHON" -m venv .venv
echo "$loaded_module" > .venv/abide_module
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
# The exact versions of the reported run need Python >= 3.12; otherwise (or if they cannot be
# installed here) pip picks the newest versions compatible with pyproject.toml.
if python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' \
    && pip install -r requirements.txt; then
  echo "Installed the exact package versions of the reported run."
else
  echo "Exact versions not available for this Python: installing the newest compatible ones."
fi
pip install -e ".[dev]"

# 3. Folders used by the Slurm scripts (Slurm does not create the log folder itself).
mkdir -p logs data

abide-connectome info
echo "Environment ready. Next: bash hpc/prepare.sh"
