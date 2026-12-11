# Running the analysis on a SLURM cluster

The full benchmark (36 pipelines × 67 outer folds, 1000 permutations, robustness checks) takes
about an hour on 32 CPU cores, so it is meant for a cluster. Everything below runs from the
project folder, here `~/fMRI`.

| Step | Where | Command | Time |
|---|---|---|---|
| 1. Get the code | login node | `git clone ... ~/fMRI` | 1 min |
| 2. Python environment | login node | `bash hpc/setup_env.sh` | 5–10 min |
| 3. Download the data | login node | `bash hpc/prepare.sh` | 10–40 min |
| 4. Synthetic smoke test | compute node | `sbatch hpc/smoke.sbatch` | 1 min |
| 5. Quick real-data run | compute node | `sbatch hpc/quick.sbatch` | 5 min (8 CPUs) |
| 6. Full benchmark | compute node | `sbatch hpc/full.sbatch` | 1 h (32 CPUs) |

Times are those measured for the reported run, without the time spent waiting in the queue.

## 1. Get the code

From GitHub (the target folder may exist if it is empty):

```bash
git clone https://github.com/Tipusultan199/fmri-connectome-abide.git ~/fMRI
cd ~/fMRI
```

If the repository is private, authenticate with a personal access token (as the password) or
an SSH key. Alternatively, upload a zip of the repository (`scp`, or the cluster's web file
manager) and unzip it so that the project files (`README.md`, `hpc/`, `src/`, ...) sit directly
in `~/fMRI`.

## 2. Python environment

```bash
bash hpc/setup_env.sh
```

The script loads a Python ≥ 3.10 environment module if it finds one (3.13 preferred), creates
`.venv/`, installs the package versions of the reported run from `requirements.txt` (on
Python ≥ 3.12; otherwise the newest compatible ones) and creates `logs/` (SLURM does not
create the log folder by itself). Every job script runs `source hpc/activate.sh`, which
re-loads the same module and activates `.venv`.

If the cluster has no recent Python module, install
[Miniforge](https://github.com/conda-forge/miniforge) in your home folder and point the script
at it:

```bash
PYTHON=~/miniforge3/bin/python bash hpc/setup_env.sh
```

## 3. Download the data (login node)

```bash
bash hpc/prepare.sh
# or, so that a dropped SSH connection does not stop it:
nohup bash hpc/prepare.sh > logs/prepare.log 2>&1 &
tail -f logs/prepare.log
```

This downloads the ROI time series of the three atlases (CC200, AAL, Harvard-Oxford) and the
phenotypes of the quality-checked ABIDE I participants (under 1 GB) from the Preprocessed
Connectomes Project's public bucket, then writes a compact cache to `data/cache/`. Compute nodes
then never need the internet. Re-running the script resumes an interrupted download.

## 4–6. Submit the jobs

```bash
sbatch hpc/smoke.sbatch     # synthetic data: checks the environment
sbatch hpc/quick.sbatch     # real data, reduced grid: checks the data
sbatch hpc/full.sbatch      # the full benchmark; also updates README.md
```

Submit each one after the previous one has finished without errors. Useful commands:

```bash
squeue -u $USER                                    # queued and running jobs
tail -f logs/abide-full-<jobid>.out                # follow a job's log
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,AllocCPUS   # after it ends
scancel <jobid>                                    # cancel a job
```

### Without the queue: an interactive session

If batch jobs wait long in the queue, run the same commands in a terminal on a compute node
you already hold, for example an Open OnDemand JupyterLab or desktop session, or
`srun --cpus-per-task=8 --mem=16G --time=02:00:00 --pty bash`. Do not run them on a login
node.

```bash
cd ~/fMRI && source hpc/activate.sh
abide-connectome run --config configs/smoke.yaml --n-jobs 4
abide-connectome run --config configs/quick.yaml --n-jobs 8
```

Set `--n-jobs` to the number of CPUs of the session. The full benchmark is best submitted
with `sbatch`, so that it keeps running when the session ends.

**After the quick run**, open `results/quick/RESULTS.md` and `results/quick/tables/qc.md`. The QC
table shows how many participants and regions each step removed. If many participants are
excluded because of empty regions, lower `max_flat_roi_fraction` in the config (more regions
are dropped instead).

## Cluster-specific settings

The job scripts request CPUs, memory and time only. If your cluster requires a partition or an
account, uncomment and edit these lines at the top of the `.sbatch` files:

```bash
#SBATCH --partition=<partition>
#SBATCH --account=<account>
```

`sinfo -s` lists the partitions and `sinfo -o "%P %l %c %m"` their time limits, CPUs and memory
per node.

## Resources and resuming

| Job | CPUs | Memory | Time limit | Reported run |
|---|---|---|---|---|
| smoke | 4 | 8 GB | 15 min | under 1 min |
| quick | 8 | 16 GB | 30 min | 4 min |
| full | 32 | 64 GB | 4 h | 58 min, peak memory 52 GB |

The number of worker processes follows `--cpus-per-task` automatically. If the full job is
killed for memory (`State = OUT_OF_MEMORY` in `sacct`), raise `--mem` or lower
`--cpus-per-task`. Each stage saves its outputs, so a job that hit the time limit can continue
with the remaining stages:

```bash
abide-connectome run --config configs/default.yaml \
    --stages permutation robustness interpret report --update-readme
```

## Bring the results back

The report, figures and tables in `results/default/` are small and meant to be committed (the
bulky `raw/` folder is git-ignored):

```bash
git add results/default README.md
git commit -m "Full benchmark results"
git push
```

or download `results/default/` with `scp` or the cluster's file manager.

## Disk space

About 2.5 GB in total: the Python environment (~1.5 GB), the downloaded and cached data
(~0.7 GB) and the results (a few MB). `data/` is never committed.
