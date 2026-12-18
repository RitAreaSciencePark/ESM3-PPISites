#!/bin/bash
#SBATCH --job-name=filter
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/data_preprocessing/log_filter_%j.out
#SBATCH --error=logs/data_preprocessing/log_filter_%j.err


# Step 4: applies the thresholds to the saved hit tables and writes the final csv files in data/.
# Removed proteins are written, with tool and partner, in removed_ids/<name>_removed.tsv.
# Steps are applied in this order: sequence hits (partners in the order given), then structure hits.
#
# CLI syntax:
#   filter_hits.py --input-csv CSV --output-csv CSV --removed-tsv TSV
#                  --sequence-hits LABEL=M8 [LABEL=M8 ...] --structure-hits LABEL=M8 [LABEL=M8 ...]
#                  --min-seq-identity X --min-tm-score X --max-evalue X
# A protein is removed when it has a hit with identity > min-seq-identity (sequence) or with
# query- OR target-normalized TM-score > min-tm-score (structure), and E-value < max-evalue.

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
M8_DIR=$PREPROC_DIR/m8_files
REMOVED_DIR=$PREPROC_DIR/removed_ids
DATA_DIR=$REPO_DIR/data
WORK_DIR=$(realpath -m "$REPO_DIR/$(get_config work_dir)")
mkdir -p "$WORK_DIR" "$REMOVED_DIR" "$DATA_DIR"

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

MIN_SEQ_IDENTITY=$(get_config min_seq_identity)
MIN_TM_SCORE=$(get_config min_tm_score)
MAX_EVALUE=$(get_config max_evalue)

# BioLiP-3693: train vs test set
python $SCRIPTS_DIR/filter_hits.py \
  --input-csv $INITIAL_DATASET_DIR/${BIOLIP_TRAIN}.csv \
  --output-csv $DATA_DIR/${BIOLIP_TRAIN}.csv \
  --removed-tsv $REMOVED_DIR/${BIOLIP_TRAIN}_removed.tsv \
  --sequence-hits ZK448=$M8_DIR/${BIOLIP_TRAIN}_vs_${TEST_SET}_mmseqs.m8 \
  --structure-hits ZK448=$M8_DIR/${BIOLIP_TRAIN}_vs_${TEST_SET}_foldseek.m8 \
  --min-seq-identity $MIN_SEQ_IDENTITY --min-tm-score $MIN_TM_SCORE --max-evalue $MAX_EVALUE

# BioLiP-3693: validation vs train, then vs test set
python $SCRIPTS_DIR/filter_hits.py \
  --input-csv $INITIAL_DATASET_DIR/${BIOLIP_VAL}.csv \
  --output-csv $DATA_DIR/${BIOLIP_VAL}.csv \
  --removed-tsv $REMOVED_DIR/${BIOLIP_VAL}_removed.tsv \
  --sequence-hits train=$M8_DIR/${BIOLIP_VAL}_vs_${BIOLIP_TRAIN}_mmseqs.m8 ZK448=$M8_DIR/${BIOLIP_VAL}_vs_${TEST_SET}_mmseqs.m8 \
  --structure-hits train=$M8_DIR/${BIOLIP_VAL}_vs_${BIOLIP_TRAIN}_foldseek.m8 ZK448=$M8_DIR/${BIOLIP_VAL}_vs_${TEST_SET}_foldseek.m8 \
  --min-seq-identity $MIN_SEQ_IDENTITY --min-tm-score $MIN_TM_SCORE --max-evalue $MAX_EVALUE

# PDBbind-1409: train vs test set
python $SCRIPTS_DIR/filter_hits.py \
  --input-csv $INITIAL_DATASET_DIR/${PDBBIND_TRAIN}.csv \
  --output-csv $DATA_DIR/${PDBBIND_TRAIN}.csv \
  --removed-tsv $REMOVED_DIR/${PDBBIND_TRAIN}_removed.tsv \
  --sequence-hits ZK448=$M8_DIR/${PDBBIND_TRAIN}_vs_${TEST_SET}_mmseqs.m8 \
  --structure-hits ZK448=$M8_DIR/${PDBBIND_TRAIN}_vs_${TEST_SET}_foldseek.m8 \
  --min-seq-identity $MIN_SEQ_IDENTITY --min-tm-score $MIN_TM_SCORE --max-evalue $MAX_EVALUE

# PDBbind-1409: validation vs train, then vs test set
python $SCRIPTS_DIR/filter_hits.py \
  --input-csv $INITIAL_DATASET_DIR/${PDBBIND_VAL}.csv \
  --output-csv $DATA_DIR/${PDBBIND_VAL}.csv \
  --removed-tsv $REMOVED_DIR/${PDBBIND_VAL}_removed.tsv \
  --sequence-hits train=$M8_DIR/${PDBBIND_VAL}_vs_${PDBBIND_TRAIN}_mmseqs.m8 ZK448=$M8_DIR/${PDBBIND_VAL}_vs_${TEST_SET}_mmseqs.m8 \
  --structure-hits train=$M8_DIR/${PDBBIND_VAL}_vs_${PDBBIND_TRAIN}_foldseek.m8 ZK448=$M8_DIR/${PDBBIND_VAL}_vs_${TEST_SET}_foldseek.m8 \
  --min-seq-identity $MIN_SEQ_IDENTITY --min-tm-score $MIN_TM_SCORE --max-evalue $MAX_EVALUE

wc -l $DATA_DIR/${BIOLIP_TRAIN}.csv $DATA_DIR/${BIOLIP_VAL}.csv $DATA_DIR/${PDBBIND_TRAIN}.csv $DATA_DIR/${PDBBIND_VAL}.csv
