#!/bin/bash
#SBATCH --job-name=foldseek_hits
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/data_preprocessing/log_foldseek_hits_%j.out
#SBATCH --error=logs/data_preprocessing/log_foldseek_hits_%j.err


# Step 3: structure hits. Saves ALL hits (no TM-score threshold yet) in m8_files/<query>_vs_<target>_foldseek.m8.
#   train vs test set | validation vs train | validation vs test set (added)
#
# CLI syntax:
#   foldseek easy-search QUERY_PDBS TARGET_PDBS OUTPUT_M8 TMP_DIR --format-output FIELDS -s SENSITIVITY -e EVALUE --threads N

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

M8_DIR=$PREPROC_DIR/m8_files
WORK_DIR=$(realpath -m "$REPO_DIR/$(get_config work_dir)")
mkdir -p "$WORK_DIR" "$M8_DIR"
export PATH=$WORK_DIR/bin:$PATH   # foldseek binary installed by 00_setup.slurm

TEST_SET=$(get_config test_set)

# dataset names (file names in initial_dataset/ without .csv)
BIOLIP_TRAIN=BioLiP-3693_train
BIOLIP_VAL=BioLiP-3693_val
PDBBIND_TRAIN=PDBbind-1409_train
PDBBIND_VAL=PDBbind-1409_val

cd "$WORK_DIR"

FOLDSEEK_SENSITIVITY=$(get_config foldseek_sensitivity)
SEARCH_EVALUE=$(get_config search_evalue)
FOLDSEEK_FORMAT="query,target,alntmscore,qtmscore,ttmscore,evalue"

run_foldseek() {   # run_foldseek QUERY_NAME TARGET_NAME
  FOLDSEEK_TMP_DIR=$(mktemp -d tmp.XXXX)
  foldseek easy-search pdb_$1 pdb_$2 $M8_DIR/$1_vs_$2_foldseek.m8 $FOLDSEEK_TMP_DIR \
    --format-output $FOLDSEEK_FORMAT -s $FOLDSEEK_SENSITIVITY -e $SEARCH_EVALUE --threads $SLURM_CPUS_PER_TASK
  rm -rf $FOLDSEEK_TMP_DIR
}

# BioLiP-3693
run_foldseek $BIOLIP_TRAIN $TEST_SET         # train vs test set
run_foldseek $BIOLIP_VAL $BIOLIP_TRAIN       # validation vs train
run_foldseek $BIOLIP_VAL $TEST_SET           # ADDED (not in the original pipeline): validation vs test set

# PDBbind-1409
run_foldseek $PDBBIND_TRAIN $TEST_SET        # train vs test set
run_foldseek $PDBBIND_VAL $PDBBIND_TRAIN     # validation vs train
run_foldseek $PDBBIND_VAL $TEST_SET          # ADDED (not in the original pipeline): validation vs test set

wc -l $M8_DIR/*_foldseek.m8
