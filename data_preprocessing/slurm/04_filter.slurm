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
# Both splits lose the proteins similar to the test set. The train-validation hits are removed from the split
# set by "remove_overlap_from" in pipeline.json: validation, training or cheapest (the one losing fewer proteins).
# Steps are applied in this order: sequence hits, then structure hits.
# Final files are named <dataset>-<N>_<split>.csv, where N is the number of proteins left in the filtered
# training split (train and validation share it), e.g. BioLiP-3433_train.csv and BioLiP-3433_val.csv.
#
# CLI syntax (one call per dataset, see filter_hits.py --help):
#   filter_hits.py --train-csv CSV --val-csv CSV --train-output-csv CSV --val-output-csv CSV
#                  --train-removed-tsv TSV --val-removed-tsv TSV
#                  --train-test-mmseqs M8 --train-test-foldseek M8 --val-test-mmseqs M8 --val-test-foldseek M8
#                  --val-train-mmseqs M8 --val-train-foldseek M8
#                  --remove-from validation|training|cheapest --min-tm-score X --max-evalue X
# A protein is flagged when it appears in a sequence hit table (the identity threshold was applied by the
# MMseqs2 search, as in the original pipeline) or has a Foldseek hit with query- OR target-normalized
# TM-score > min-tm-score and E-value < max-evalue.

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
BIOLIP_TRAIN=BioLiP-4187_train
BIOLIP_VAL=BioLiP-4187_val
PDBBIND_TRAIN=PDBbind-1575_train
PDBBIND_VAL=PDBbind-1575_val

cd "$WORK_DIR"

rename_final() {   # rename_final TRAIN_NAME VAL_NAME: data/<dataset>-<initial N>_<split>.csv -> <dataset>-<final N>_<split>.csv
  local dataset=${1%-*}   # "BioLiP-4187_train" -> "BioLiP"
  local n=$(( $(wc -l < "$DATA_DIR/$1.csv") - 1 ))   # data rows of the filtered train csv (header excluded)
  mv "$DATA_DIR/$1.csv" "$DATA_DIR/${dataset}-${n}_train.csv"
  mv "$DATA_DIR/$2.csv" "$DATA_DIR/${dataset}-${n}_val.csv"
  echo "[INFO] $dataset: final files ${dataset}-${n}_train.csv and ${dataset}-${n}_val.csv"
}

MIN_TM_SCORE=$(get_config min_tm_score)
MAX_EVALUE=$(get_config max_evalue)
REMOVE_FROM=$(get_config remove_overlap_from)

# BioLiP-4187: train and validation vs test set, validation vs train
python $SCRIPTS_DIR/filter_hits.py \
  --train-csv $INITIAL_DATASET_DIR/${BIOLIP_TRAIN}.csv \
  --val-csv $INITIAL_DATASET_DIR/${BIOLIP_VAL}.csv \
  --train-output-csv $DATA_DIR/${BIOLIP_TRAIN}.csv \
  --val-output-csv $DATA_DIR/${BIOLIP_VAL}.csv \
  --train-removed-tsv $REMOVED_DIR/${BIOLIP_TRAIN}_removed.tsv \
  --val-removed-tsv $REMOVED_DIR/${BIOLIP_VAL}_removed.tsv \
  --train-test-mmseqs $M8_DIR/${BIOLIP_TRAIN}_vs_${TEST_SET}_mmseqs.m8 \
  --train-test-foldseek $M8_DIR/${BIOLIP_TRAIN}_vs_${TEST_SET}_foldseek.m8 \
  --val-test-mmseqs $M8_DIR/${BIOLIP_VAL}_vs_${TEST_SET}_mmseqs.m8 \
  --val-test-foldseek $M8_DIR/${BIOLIP_VAL}_vs_${TEST_SET}_foldseek.m8 \
  --val-train-mmseqs $M8_DIR/${BIOLIP_VAL}_vs_${BIOLIP_TRAIN}_mmseqs.m8 \
  --val-train-foldseek $M8_DIR/${BIOLIP_VAL}_vs_${BIOLIP_TRAIN}_foldseek.m8 \
  --remove-from $REMOVE_FROM --min-tm-score $MIN_TM_SCORE --max-evalue $MAX_EVALUE
rename_final $BIOLIP_TRAIN $BIOLIP_VAL

# PDBbind-1575: train and validation vs test set, validation vs train
python $SCRIPTS_DIR/filter_hits.py \
  --train-csv $INITIAL_DATASET_DIR/${PDBBIND_TRAIN}.csv \
  --val-csv $INITIAL_DATASET_DIR/${PDBBIND_VAL}.csv \
  --train-output-csv $DATA_DIR/${PDBBIND_TRAIN}.csv \
  --val-output-csv $DATA_DIR/${PDBBIND_VAL}.csv \
  --train-removed-tsv $REMOVED_DIR/${PDBBIND_TRAIN}_removed.tsv \
  --val-removed-tsv $REMOVED_DIR/${PDBBIND_VAL}_removed.tsv \
  --train-test-mmseqs $M8_DIR/${PDBBIND_TRAIN}_vs_${TEST_SET}_mmseqs.m8 \
  --train-test-foldseek $M8_DIR/${PDBBIND_TRAIN}_vs_${TEST_SET}_foldseek.m8 \
  --val-test-mmseqs $M8_DIR/${PDBBIND_VAL}_vs_${TEST_SET}_mmseqs.m8 \
  --val-test-foldseek $M8_DIR/${PDBBIND_VAL}_vs_${TEST_SET}_foldseek.m8 \
  --val-train-mmseqs $M8_DIR/${PDBBIND_VAL}_vs_${PDBBIND_TRAIN}_mmseqs.m8 \
  --val-train-foldseek $M8_DIR/${PDBBIND_VAL}_vs_${PDBBIND_TRAIN}_foldseek.m8 \
  --remove-from $REMOVE_FROM --min-tm-score $MIN_TM_SCORE --max-evalue $MAX_EVALUE

rename_final $PDBBIND_TRAIN $PDBBIND_VAL

wc -l $DATA_DIR/BioLiP-*_{train,val}.csv $DATA_DIR/PDBbind-*_{train,val}.csv
