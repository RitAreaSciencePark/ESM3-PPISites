#!/bin/bash
#SBATCH --job-name=db55
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=logs/data_preprocessing/log_db55_%j.out
#SBATCH --error=logs/data_preprocessing/log_db55_%j.err

# Step 6 (independent of steps 1-5): extracts the heterodimer cases of Docking Benchmark 5.5
#         initial_dataset/DB5_docking_benchmark_2026.html -> initial_dataset/DB5.5_heterodimers.tsv
#
# CLI syntax:
#   db55_table.py --input HTML --output TSV

set -e

echo "[SLURM-INFO] $SLURM_JOB_NAME started: job $SLURM_JOB_ID on $(hostname) at $(date)"

final_log() {   # also printed when the step fails
  EXIT_CODE=$?
  MAX_MEMORY=$(sstat -j "${SLURM_JOB_ID}.batch" --noheader --format=MaxRSS 2>/dev/null | tr -d ' ')
  echo "[SLURM-INFO] $SLURM_JOB_NAME finished in $SECONDS s | max memory ${MAX_MEMORY:-n/a} | exit code $EXIT_CODE | $(date)"
}
trap final_log EXIT

REPO_DIR=$PWD   # slurm jobs are submitted from the repository root
[ "$(basename "$REPO_DIR")" = "ESM3-PPISites" ] && [ -e "$REPO_DIR/.git" ] || { echo "ERROR: run from the root of the ESM3-PPISites repository (where .git is)" >&2; exit 1; }
PREPROC_DIR=$REPO_DIR/data_preprocessing
INITIAL_DATASET_DIR=$PREPROC_DIR/initial_dataset

python3 $PREPROC_DIR/scripts/db55_table.py \
  --input $INITIAL_DATASET_DIR/DB5_docking_benchmark_2026.html \
  --output $INITIAL_DATASET_DIR/DB5.5_heterodimers.tsv
