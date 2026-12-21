#!/bin/bash
#SBATCH --job-name=db55
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/data_preprocessing/log_db55_%j.out
#SBATCH --error=logs/data_preprocessing/log_db55_%j.err

# Step 6 (independent of steps 1-5, needs internet): Docking Benchmark 5.5
#   1. extracts the heterodimer cases: initial_dataset/DB5_docking_benchmark_2026.html -> initial_dataset/DB5.5_heterodimers.tsv
#   2. downloads their mmCIF files and saves every involved chain: db55_structures/mmcif/<ID>.cif and db55_structures/chains/<ID>_<chain>.pdb (git-ignored);
#      cases with a chain that cannot be extracted are skipped and listed in db55_structures/skipped_complexes.tsv
#   3. aligns the observed sequence of every chain to its mmCIF reference sequence and saves the alignment, the gap statistics (quality control,
#      no case is removed yet) and the reference sequences: db55_structures/alignment/
#   4. pairs the bound and unbound chains of each case and records whether their reference sequences differ: alignment/chain_pairs.tsv
#
# CLI syntax:
#   db55_table.py --input HTML --output TSV
#   db55_structures.py --table TSV --output-dir DIR
#   db55_alignment.py --case-chains TSV --mmcif-dir DIR --output-dir DIR
#   db55_chain_pairs.py --table TSV --case-chains TSV --alignment TSV --output TSV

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
CONFIG_FILE=$PREPROC_DIR/config/pipeline.json

get_config() {   # get_config KEY: prints the value (lists are space separated)
  jq -r --arg key "$1" '.[$key] // empty | if type == "array" then join(" ") else . end' "$CONFIG_FILE"
}

source "$REPO_DIR/.env"
source "${CONDA_SH:?CONDA_SH missing: run 00_setup.slurm first}"
conda activate "$(get_config conda_env)"

python $PREPROC_DIR/scripts/db55_table.py \
  --input $INITIAL_DATASET_DIR/DB5_docking_benchmark_2026.html \
  --output $INITIAL_DATASET_DIR/DB5.5_heterodimers.tsv

python $PREPROC_DIR/scripts/db55_structures.py \
  --table $INITIAL_DATASET_DIR/DB5.5_heterodimers.tsv \
  --output-dir $PREPROC_DIR/db55_structures

python $PREPROC_DIR/scripts/db55_alignment.py \
  --case-chains $PREPROC_DIR/db55_structures/case_chains.tsv \
  --mmcif-dir $PREPROC_DIR/db55_structures/mmcif \
  --output-dir $PREPROC_DIR/db55_structures/alignment

python $PREPROC_DIR/scripts/db55_chain_pairs.py \
  --table $INITIAL_DATASET_DIR/DB5.5_heterodimers.tsv \
  --case-chains $PREPROC_DIR/db55_structures/case_chains.tsv \
  --alignment $PREPROC_DIR/db55_structures/alignment/chain_alignment.tsv \
  --output $PREPROC_DIR/db55_structures/alignment/chain_pairs.tsv
