#!/bin/bash
#SBATCH --job-name=setup
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/data_preprocessing/log_setup_%j.out
#SBATCH --error=logs/data_preprocessing/log_setup_%j.err

# Step 0 (once, needs internet): checks .env, config and inputs, then creates the conda env and the binaries.
# Run it with:  bash data_preprocessing/slurm/00_setup.slurm
# It stops before doing anything if something required is missing.

set -e

echo "[BASH-INFO] setup started on $(hostname) at $(date)"

final_log() {   # also printed when the setup fails
  EXIT_CODE=$?
  echo "[BASH-INFO] setup finished in $SECONDS s | exit code $EXIT_CODE | $(date)"
}
trap final_log EXIT

REPO_DIR=$PWD   # slurm jobs are submitted from the repository root
[ "$(basename "$REPO_DIR")" = "ESM3-PPISites" ] && [ -e "$REPO_DIR/.git" ] || { echo "ERROR: run from the root of the ESM3-PPISites repository (where .git is)" >&2; exit 1; }
PREPROC_DIR=$REPO_DIR/data_preprocessing
INITIAL_DATASET_DIR=$PREPROC_DIR/initial_dataset
CONFIG_FILE=$PREPROC_DIR/config/pipeline.json

get_config() {   # get_config KEY: prints the value (lists are space separated)
  jq -r --arg key "$1" '.[$key] // empty | if type == "array" then join(" ") else . end' "$CONFIG_FILE"
}

ERROR_FOUND=0
fail() { echo "ERROR: $1" >&2; ERROR_FOUND=1; }

# tools (jq reads the config, so it is checked first)
for TOOL in git curl tar jq; do
  command -v $TOOL > /dev/null || fail "required tool not found: $TOOL"
done
command -v jq > /dev/null || { echo "setup aborted: jq is needed to read the config" >&2; exit 1; }

# configuration
if [ -f "$CONFIG_FILE" ]; then
  for KEY in work_dir conda_env python_version datasets test_set mmseqs_url foldseek_url \
             mmseqs_sensitivity foldseek_sensitivity search_evalue min_seq_identity max_evalue min_tm_score; do
    [ -n "$(get_config $KEY)" ] || fail "config key missing: $KEY"
  done
else
  fail "config file missing: $CONFIG_FILE"
fi

# secrets
if [ -f "$REPO_DIR/.env" ]; then
  HF_TOKEN_VALUE=$(grep '^HF_TOKEN=' "$REPO_DIR/.env" | cut -d= -f2-)
  case "$HF_TOKEN_VALUE" in ""|hf_xxx*|your_*) fail "HF_TOKEN is not set in .env" ;; esac
  CONDA_SH_VALUE=$(grep '^CONDA_SH=' "$REPO_DIR/.env" | cut -d= -f2-)
  [ -z "$CONDA_SH_VALUE" ] || [ -f "$CONDA_SH_VALUE" ] || fail "CONDA_SH does not point to a file: $CONDA_SH_VALUE"
else
  fail ".env missing (copy .env.example to .env and set HF_TOKEN)"
fi

# inputs
[ -f "$REPO_DIR/requirements.txt" ] || fail "requirements.txt not found"
if [ -f "$CONFIG_FILE" ]; then
  for DATASET in $(get_config datasets); do
    for SPLIT in train val; do
      [ -f "$INITIAL_DATASET_DIR/${DATASET}_$SPLIT.csv" ] || fail "initial dataset file missing: ${DATASET}_$SPLIT.csv"
    done
  done
  [ -f "$INITIAL_DATASET_DIR/$(get_config test_set).csv" ] || fail "initial dataset file missing: $(get_config test_set).csv"
fi

[ "$ERROR_FOUND" -eq 0 ] || { echo "setup aborted: fix the errors above" >&2; exit 1; }

set -a; source "$REPO_DIR/.env"; set +a
WORK_DIR=$(realpath -m "$REPO_DIR/$(get_config work_dir)")
mkdir -p "$WORK_DIR/bin"

# conda: remember where conda.sh is, the compute nodes do not have conda in their PATH
CONDA_SH=${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}
grep -q '^CONDA_SH=' "$REPO_DIR/.env" || echo "CONDA_SH=$CONDA_SH" >> "$REPO_DIR/.env"

source "$CONDA_SH"
conda create -y -n "$(get_config conda_env)" python="$(get_config python_version)"
conda activate "$(get_config conda_env)"
pip install -q -r "$REPO_DIR/requirements.txt"

# mmseqs2 and foldseek binaries
cd "$WORK_DIR"
curl -sL "$(get_config mmseqs_url)" | tar -xz
curl -sL "$(get_config foldseek_url)" | tar -xz
cp mmseqs/bin/mmseqs foldseek/bin/foldseek bin/

python -c "import torch, pandas, matplotlib; from esm.models.esm3 import ESM3; print('env ok')"
