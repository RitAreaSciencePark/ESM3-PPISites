#!/bin/bash
#SBATCH --job-name=db55_filter
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=logs/data_preprocessing/log_db55_filter_%j.out
#SBATCH --error=logs/data_preprocessing/log_db55_filter_%j.err

# Step 7: removes from the DB5.5 heterodimers (step 6) every case with a sequence or structure hit in the filtered training sets.
#   1. MMseqs2 search of the reference sequences of all the chains of step 6 against each training set (same commands as step 1)
#      -> m8_files/DB5.5_chains_vs_<train>_mmseqs.m8
#   2. Foldseek search of the chains against the structures of each training set -> m8_files/DB5.5_chains_vs_<train>_foldseek.m8
#   3. a case is discarded when any of its chains (bound complex, unbound 1, unbound 2) has a hit (MMseqs2: identity >= min_seq_identity;
#      Foldseek: E-value < max_evalue and query or target TM-score > min_tm_score of pipeline.json) with a protein of a filtered
#      training set (data/, step 4)
#   -> data/DB5.5_heterodimers_filtered.tsv (kept cases) and removed_ids/DB5.5_removed.tsv (flagged hits)
# Needs steps 1 (training fasta), 2 (structures), 4 (filtered training sets) and 6 (chains and sequences).
#
# CLI syntax:
#   mmseqs createdb FASTA DB
#   mmseqs search QUERY_DB TARGET_DB RESULT_DB TMP_DIR --threads N -s SENSITIVITY --min-seq-id IDENTITY
#   mmseqs convertalis QUERY_DB TARGET_DB RESULT_DB OUTPUT_M8
#   foldseek easy-search QUERY_PDBS TARGET_PDBS OUTPUT_M8 TMP_DIR --format-output FIELDS -s SENSITIVITY -e EVALUE --threads N
#   db55_filter.py --table TSV --case-chains TSV --config JSON --train NAME FOLDSEEK_M8 MMSEQS_M8 FILTERED_TRAIN_CSV [--train ...] --output TSV --removed-output TSV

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
STRUCTURES_DIR=$PREPROC_DIR/db55_structures
M8_DIR=$PREPROC_DIR/m8_files
REMOVED_DIR=$PREPROC_DIR/removed_ids
DATA_DIR=$REPO_DIR/data
WORK_DIR=$(realpath -m "$REPO_DIR/$(get_config work_dir)")
mkdir -p "$WORK_DIR" "$M8_DIR" "$REMOVED_DIR" "$DATA_DIR"

source "$REPO_DIR/.env"
source "${CONDA_SH:?CONDA_SH missing: run 00_setup.slurm first}"
conda activate "$(get_config conda_env)"
export PATH=$WORK_DIR/bin:$PATH   # foldseek binary installed by 00_setup.slurm

[ -f "$STRUCTURES_DIR/case_chains.tsv" ] || { echo "ERROR: $STRUCTURES_DIR/case_chains.tsv missing: run 06_db55_table.slurm first" >&2; exit 1; }

cd "$WORK_DIR"

FOLDSEEK_SENSITIVITY=$(get_config foldseek_sensitivity)
SEARCH_EVALUE=$(get_config search_evalue)
MMSEQS_SENSITIVITY=$(get_config mmseqs_sensitivity)
MIN_SEQ_IDENTITY=$(get_config min_seq_identity)
FOLDSEEK_FORMAT="query,target,alntmscore,qtmscore,ttmscore,evalue"

TRAIN_ARGS=()
for DATASET in $(get_config datasets); do
  TRAIN=${DATASET}_train                                        # structures of the initial training split: pdb_<TRAIN>
  FILTERED_CSV=$(ls $DATA_DIR/${DATASET%-*}-*_train.csv)        # filtered training split written by step 4
  MMSEQS_M8=$M8_DIR/DB5.5_chains_vs_${TRAIN}_mmseqs.m8
  FOLDSEEK_M8=$M8_DIR/DB5.5_chains_vs_${TRAIN}_foldseek.m8
  TMP_DIR=$(mktemp -d tmp.XXXX)
  mmseqs createdb $STRUCTURES_DIR/alignment/sequences.fasta $TMP_DIR/query_db
  mmseqs createdb $FASTA_DIR/$TRAIN.fasta $TMP_DIR/target_db
  mmseqs search $TMP_DIR/query_db $TMP_DIR/target_db $TMP_DIR/result_db $TMP_DIR/tmp_calc \
    --threads $SLURM_CPUS_PER_TASK -s $MMSEQS_SENSITIVITY --min-seq-id $MIN_SEQ_IDENTITY
  mmseqs convertalis $TMP_DIR/query_db $TMP_DIR/target_db $TMP_DIR/result_db $MMSEQS_M8
  foldseek easy-search $STRUCTURES_DIR/chains pdb_$TRAIN $FOLDSEEK_M8 $TMP_DIR/foldseek_tmp \
    --format-output $FOLDSEEK_FORMAT -s $FOLDSEEK_SENSITIVITY -e $SEARCH_EVALUE --threads $SLURM_CPUS_PER_TASK
  rm -rf $TMP_DIR
  TRAIN_ARGS+=(--train ${DATASET%-*} $FOLDSEEK_M8 $MMSEQS_M8 $FILTERED_CSV)
done

python $SCRIPTS_DIR/db55_filter.py --table $INITIAL_DATASET_DIR/DB5.5_heterodimers.tsv \
  --case-chains $STRUCTURES_DIR/case_chains.tsv --config $CONFIG_FILE "${TRAIN_ARGS[@]}" \
  --output $DATA_DIR/DB5.5_heterodimers_filtered.tsv --removed-output $REMOVED_DIR/DB5.5_removed.tsv
