#!/bin/bash
#SBATCH --job-name=esm3
#SBATCH --partition=H100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:H100:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/data_preprocessing/log_esm3_%j.out
#SBATCH --error=logs/data_preprocessing/log_esm3_%j.err


# Step 2: ESM3 structures of every initial csv (kept in the work dir, too big for git).
# HF_TOKEN is read from .env. Structures that already exist are never regenerated.

set -e

echo "[SLURM-INFO] $SLURM_JOB_NAME started: job $SLURM_JOB_ID on $(hostname) at $(date)"

final_log() {   # also printed when a step fails
  EXIT_CODE=$?
  MAX_MEMORY=$(sstat -j "${SLURM_JOB_ID}.batch" --noheader --format=MaxRSS 2>/dev/null | tr -d ' ')
  echo "[SLURM-INFO] $SLURM_JOB_NAME finished in $SECONDS s | max memory ${MAX_MEMORY:-n/a} | exit code $EXIT_CODE | $(date)"
}
trap final_log EXIT

REPO_DIR=$PWD   # slurm jobs are submitted from the repository root
[ "$(basename "$REPO_DIR")" = "ESM3-PPISites" ] && [ -e "$REPO_DIR/.git" ] || { echo "ERROR: run from the root of the ESM3-PPISites repository (where .git is)" >&2; exit 1; }
PREPROC_DIR=$REPO_DIR/data_preprocessing
CONFIG_FILE=$PREPROC_DIR/config/pipeline.json

get_config() {   # get_config KEY: prints the value (lists are space separated)
  jq -r --arg key "$1" '.[$key] // empty | if type == "array" then join(" ") else . end' "$CONFIG_FILE"
}

SCRIPTS_DIR=$PREPROC_DIR/scripts
INITIAL_DATASET_DIR=$PREPROC_DIR/initial_dataset
WORK_DIR=$(realpath -m "$REPO_DIR/$(get_config work_dir)")
mkdir -p "$WORK_DIR"

source "$REPO_DIR/.env"
source "${CONDA_SH:?CONDA_SH missing: run 00_setup.slurm first}"
conda activate "$(get_config conda_env)"
export HF_TOKEN HF_HOME=$WORK_DIR/hf_cache

TEST_SET=$(get_config test_set)
DATASETS=$(get_config datasets)

cd "$WORK_DIR"

: "${HF_TOKEN:?HF_TOKEN missing in .env}"

extract_missing() {   # extract_missing INPUT_CSV OUTPUT_FOLDER
  EXPECTED_COUNT=$(( $(grep -c '' $1) - 1 ))   # csv rows without the header
  EXISTING_COUNT=$(find $2 -name '*_esm3.pdb' 2>/dev/null | wc -l)
  if [ "$EXISTING_COUNT" -ge "$EXPECTED_COUNT" ]; then
    echo "$2: all $EXPECTED_COUNT structures present, python not started"
  else
    echo "$2: $EXISTING_COUNT of $EXPECTED_COUNT structures present, generating the missing ones"
    python $SCRIPTS_DIR/extraction.py $1 $2
  fi
}

extract_missing $INITIAL_DATASET_DIR/$TEST_SET.csv pdb_$TEST_SET

for DATASET in $DATASETS; do
  for SPLIT in train val; do
    extract_missing $INITIAL_DATASET_DIR/${DATASET}_$SPLIT.csv pdb_${DATASET}_$SPLIT
  done
done


