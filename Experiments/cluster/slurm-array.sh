#!/usr/bin/env bash
#SBATCH --job-name=sparse-bandit
#SBATCH --cpus-per-task=1
#SBATCH --signal=USR1@120
#SBATCH --requeue
#SBATCH --output=slurm-%A_%a.log
# Supply array, memory, time, partition and account after checking the site.
set -euo pipefail
: "${PROJECT_ROOT:=${SLURM_SUBMIT_DIR:?set PROJECT_ROOT}}"
export PROJECT_ROOT
exec bash "$PROJECT_ROOT/Experiments/cluster/array-entry.sh" run
