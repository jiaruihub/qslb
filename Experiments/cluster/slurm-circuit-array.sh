#!/usr/bin/env bash
#SBATCH --job-name=qae-gates
#SBATCH --cpus-per-task=1
#SBATCH --signal=USR1@120
#SBATCH --requeue
#SBATCH --output=qae-gates-%A_%a.log
# Supply site resources and the frozen request manifest's task count explicitly.
set -euo pipefail
: "${PROJECT_ROOT:=${SLURM_SUBMIT_DIR:?set PROJECT_ROOT}}"
export PROJECT_ROOT
exec bash "$PROJECT_ROOT/Experiments/cluster/array-entry.sh" circuit-run
