#!/bin/bash
#SBATCH --job-name=mmseqs_hits
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=30G
#SBATCH --time=04:00:00
#SBATCH --output=logs/data_preprocessing/log_mmseqs_hits_%j.out
#SBATCH --error=logs/data_preprocessing/log_mmseqs_hits_%j.err


# Step 1: sequence hits, with the commands of the original mmseq2_clean_leakage.sh (identity >= min_seq_identity, E-value 1e-3 default).
# The matches table, which the original script deleted, is kept in m8_files/<query>_vs_<target>_mmseqs.m8.
#   train vs test set | validation vs train | validation vs test set (added)
#
# CLI syntax:
#   create_fasta.py INPUT_CSV --output-dir FASTA_DIR
#   mmseqs createdb FASTA DB
#   mmseqs search QUERY_DB TARGET_DB RESULT_DB TMP_DIR --threads N -s SENSITIVITY --min-seq-id IDENTITY
#   mmseqs convertalis QUERY_DB TARGET_DB RESULT_DB OUTPUT_M8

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
FASTA_DIR=$PREPROC_DIR/dataset_fasta
M8_DIR=$PREPROC_DIR/m8_files
WORK_DIR=$(realpath -m "$REPO_DIR/$(get_config work_dir)")
mkdir -p "$WORK_DIR" "$FASTA_DIR" "$M8_DIR"

source "$REPO_DIR/.env"
source "${CONDA_SH:?CONDA_SH missing: run 00_setup.slurm first}"
conda activate "$(get_config conda_env)"
export PATH=$WORK_DIR/bin:$PATH

TEST_SET=$(get_config test_set)

# dataset names (file names in initial_dataset/ without .csv)
BIOLIP_TRAIN=BioLiP-3693_train
BIOLIP_VAL=BioLiP-3693_val
PDBBIND_TRAIN=PDBbind-1409_train
PDBBIND_VAL=PDBbind-1409_val

cd "$WORK_DIR"

MMSEQS_SENSITIVITY=$(get_config mmseqs_sensitivity)
MIN_SEQ_IDENTITY=$(get_config min_seq_identity)

# fasta files of every initial csv
for CSV_FILE in $INITIAL_DATASET_DIR/*.csv; do
  python $SCRIPTS_DIR/create_fasta.py $CSV_FILE --output-dir $FASTA_DIR
done

search_mmseqs() {   # search_mmseqs QUERY_NAME TARGET_NAME: same commands as the original script, matches table kept
  MMSEQS_TMP_DIR=$(mktemp -d tmp.XXXX)
  mmseqs createdb $FASTA_DIR/$1.fasta $MMSEQS_TMP_DIR/query_db
  mmseqs createdb $FASTA_DIR/$2.fasta $MMSEQS_TMP_DIR/target_db
  mmseqs search $MMSEQS_TMP_DIR/query_db $MMSEQS_TMP_DIR/target_db $MMSEQS_TMP_DIR/result_db $MMSEQS_TMP_DIR/tmp_calc \
    --threads $SLURM_CPUS_PER_TASK -s $MMSEQS_SENSITIVITY --min-seq-id $MIN_SEQ_IDENTITY
  mmseqs convertalis $MMSEQS_TMP_DIR/query_db $MMSEQS_TMP_DIR/target_db $MMSEQS_TMP_DIR/result_db $M8_DIR/$1_vs_$2_mmseqs.m8
  rm -rf $MMSEQS_TMP_DIR
}

# BioLiP-3693
search_mmseqs $BIOLIP_TRAIN $TEST_SET        # train vs test set
search_mmseqs $BIOLIP_VAL $BIOLIP_TRAIN      # validation vs train
search_mmseqs $BIOLIP_VAL $TEST_SET          # ADDED (not in the original pipeline): validation vs test set

# PDBbind-1409
search_mmseqs $PDBBIND_TRAIN $TEST_SET       # train vs test set
search_mmseqs $PDBBIND_VAL $PDBBIND_TRAIN    # validation vs train
search_mmseqs $PDBBIND_VAL $TEST_SET         # ADDED (not in the original pipeline): validation vs test set

wc -l $M8_DIR/*_mmseqs.m8
