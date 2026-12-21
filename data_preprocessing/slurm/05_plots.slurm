#!/bin/bash
#SBATCH --job-name=plots
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/data_preprocessing/log_plots_%j.out
#SBATCH --error=logs/data_preprocessing/log_plots_%j.err


# Step 5: Plots of the results: Sankey plot of the dataset sizes along the pipeline -> data_preprocessing/dataset_sankey.png
#         and scatter of the Foldseek hits (x qTM, y tTM, color E-value) -> data_preprocessing/foldseek_scatter_train.png and foldseek_scatter_validation.png
#
# CLI syntax:
#   plot_results.py --output PNG --scatter-train-output PNG --scatter-val-output PNG --m8-dir DIR --config JSON --test-csv CSV
#                  --dataset NAME TRAIN_INITIAL_CSV TRAIN_REMOVED_TSV VAL_INITIAL_CSV VAL_REMOVED_TSV [--dataset ...]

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
REMOVED_DIR=$PREPROC_DIR/removed_ids
WORK_DIR=$(realpath -m "$REPO_DIR/$(get_config work_dir)")
mkdir -p "$WORK_DIR"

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

python $SCRIPTS_DIR/plot_results.py --output $PREPROC_DIR/dataset_sankey.png \
  --scatter-train-output $PREPROC_DIR/foldseek_scatter_train.png --scatter-val-output $PREPROC_DIR/foldseek_scatter_validation.png --m8-dir $PREPROC_DIR/m8_files --config $CONFIG_FILE --test-csv $INITIAL_DATASET_DIR/$TEST_SET.csv \
  --dataset BioLiP \
    $INITIAL_DATASET_DIR/${BIOLIP_TRAIN}.csv $REMOVED_DIR/${BIOLIP_TRAIN}_removed.tsv \
    $INITIAL_DATASET_DIR/${BIOLIP_VAL}.csv $REMOVED_DIR/${BIOLIP_VAL}_removed.tsv \
  --dataset PDBbind \
    $INITIAL_DATASET_DIR/${PDBBIND_TRAIN}.csv $REMOVED_DIR/${PDBBIND_TRAIN}_removed.tsv \
    $INITIAL_DATASET_DIR/${PDBBIND_VAL}.csv $REMOVED_DIR/${PDBBIND_VAL}_removed.tsv
