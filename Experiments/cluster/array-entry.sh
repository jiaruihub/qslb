#!/usr/bin/env bash
# Slurm spools batch scripts, so the project path cannot come from dirname $0.
set -euo pipefail
: "${PROJECT_ROOT:?set PROJECT_ROOT to the checkout on shared storage}"
: "${MANIFEST:?set MANIFEST to a frozen manifest generated on this environment}"
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to a persistent shared directory}"
: "${SLURM_ARRAY_TASK_ID:?use a task array}"
command_name="${1:?run or circuit-run required}"
case "$command_name" in run|circuit-run) ;; *) exit 2 ;; esac
PYTHON_BIN="${PYTHON_BIN:-python}"
BLAS_THREADS="${BLAS_THREADS:-1}"
export OMP_NUM_THREADS="$BLAS_THREADS" OPENBLAS_NUM_THREADS="$BLAS_THREADS"
export MKL_NUM_THREADS="$BLAS_THREADS" NUMEXPR_NUM_THREADS="$BLAS_THREADS"
export VECLIB_MAXIMUM_THREADS="$BLAS_THREADS" PYTHONDONTWRITEBYTECODE=1
cd "$PROJECT_ROOT"
arguments=(-B -m Experiments --blas-threads "$BLAS_THREADS" "$command_name"
    --manifest "$MANIFEST" --task-index "$SLURM_ARRAY_TASK_ID"
    --output "$OUTPUT_ROOT" --resume)
if [[ -n "${SESSION_SECONDS:-}" ]]; then arguments+=(--session-seconds "$SESSION_SECONDS"); fi
# Set only after independently verifying that a former remote owner has stopped.
if [[ "${RECOVER_LOCK:-0}" == 1 ]]; then arguments+=(--recover-lock); fi
# srun makes Python a job step that can receive Slurm's advance USR1 signal.
set +e
srun "$PYTHON_BIN" "${arguments[@]}"
status=$?
set -e
if [[ "$status" == 75 && "${AUTO_REQUEUE:-0}" == 1 ]]; then
    job="${SLURM_ARRAY_JOB_ID:?}_${SLURM_ARRAY_TASK_ID}"
    scontrol requeue "$job"
    exit 0
fi
exit "$status"
