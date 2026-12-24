#!/bin/bash
#SBATCH --job-name=statistics
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/finetuning/statistics_%j.out

set -euo pipefail

# Run it from the repository root: sbatch finetuning/slurm/run_statistics.slurm <experiment_name>
echo "[SLURM-INFO] $SLURM_JOB_NAME started: job $SLURM_JOB_ID on $(hostname) at $(date)"

final_log() {   # also printed when a step fails
  EXIT_CODE=$?
  MAX_MEMORY=$(sstat -j "${SLURM_JOB_ID}.batch" --noheader --format=MaxRSS 2>/dev/null | tr -d ' ')
  echo "[SLURM-INFO] $SLURM_JOB_NAME finished in $SECONDS s | max memory ${MAX_MEMORY:-n/a} | exit code $EXIT_CODE | $(date)"
}
trap final_log EXIT

REPO_DIR=$PWD   # slurm jobs are submitted from the repository root
[ "$(basename "$REPO_DIR")" = "ESM3-PPISites" ] && [ -e "$REPO_DIR/.git" ] || { echo "ERROR: run from the root of the ESM3-PPISites repository (where .git is)" >&2; exit 1; }
CONFIG_FILE=$REPO_DIR/data_preprocessing/config/pipeline.json

get_config() {   # get_config KEY: prints the value (lists are space separated)
  jq -r --arg key "$1" '.[$key] // empty | if type == "array" then join(" ") else . end' "$CONFIG_FILE"
}

cd "$REPO_DIR/finetuning" || exit 1
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
echo "Working directory: $(pwd)"

SELECT_SCRIPT=""
for candidate in src/select_final.py src/select_final.py; do
    [[ -f "$candidate" ]] && { SELECT_SCRIPT="$candidate"; break; }
done
if [[ -z "$SELECT_SCRIPT" || ! -f src/ppi_metrics.py || ! -f src/seed_tables.py ]]; then
    echo "Missing in $(pwd): src/ needs ppi_metrics.py, seed_tables.py and"
    echo "select_final.py (or select_final.py)."
    exit 1
fi

# Environment created by data_preprocessing/slurm/00_setup.slurm (run here when missing)
CONDA_ENV=$(get_config conda_env)
env_ready() {   # true when .env knows conda.sh and the environment exists
    local conda_sh
    conda_sh=$(grep '^CONDA_SH=' "$REPO_DIR/.env" 2>/dev/null | cut -d= -f2-)
    set +u   # the conda scripts use unset variables
    [[ -n "$conda_sh" && -f "$conda_sh" ]] && source "$conda_sh" \
        && conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"
    local status=$?
    set -u
    return $status
}
if ! env_ready; then
    echo "Environment $CONDA_ENV not found: running data_preprocessing/slurm/00_setup.slurm"
    (cd "$REPO_DIR" && bash data_preprocessing/slurm/00_setup.slurm)
    env_ready || { echo "ERROR: environment $CONDA_ENV still missing after the setup" >&2; exit 1; }
fi
set +u
set -a; source "$REPO_DIR/.env"; set +a
conda activate "$CONDA_ENV" || { echo "ERROR: cannot activate $CONDA_ENV" >&2; exit 1; }
set -u

DATASET="${1:-${DATASET:-}}"
FT_OUTPUT_DIR="${FT_OUTPUT_DIR:-results_finetuning}"
SELECT_METRIC="${SELECT_METRIC:-eval_f1}"
MAIN_THRESHOLD="${MAIN_THRESHOLD:-0.7}"
THRESHOLDS="${THRESHOLDS:-0.5,0.6,0.7}"

tag=""
dataset_args=()
if [[ -n "$DATASET" ]]; then
    tag="_$DATASET"
    dataset_args=(--dataset "$DATASET")
fi

# -----------------------------------------------------------------------------
# 1. Rank the seeds, on validation
# -----------------------------------------------------------------------------
echo "Ranking the seeds on $SELECT_METRIC (validation)"
select_out=$(python -u "$SELECT_SCRIPT" \
    --output_dir "$FT_OUTPUT_DIR" \
    --metric "$SELECT_METRIC" \
    ${dataset_args[@]+"${dataset_args[@]}"})
echo "$select_out"

resolved=$(sed -n 's/^RESOLVED_DATASET=//p' <<< "$select_out" | tail -1)
BEST_SEED=$(sed -n 's/^BEST_SEED=//p' <<< "$select_out" | tail -1)
if [[ -n "$resolved" ]]; then
    DATASET="$resolved"
    tag="_$DATASET"
    dataset_args=(--dataset "$DATASET")
fi
[[ -n "$BEST_SEED" ]] || { echo "No seed was ranked first"; exit 1; }
echo "Dataset: ${DATASET:-(only one)}"
echo "Best seed on validation: $BEST_SEED"

# -----------------------------------------------------------------------------
# 2. Tables over every seed, from the test predictions
# -----------------------------------------------------------------------------
FT_GLOB="${FT_GLOB:-$FT_OUTPUT_DIR/predictions/preds_ft_*${DATASET}*seed*.csv}"
if ! compgen -G "$FT_GLOB" > /dev/null; then
    echo "No test predictions match $FT_GLOB"
    ls "$FT_OUTPUT_DIR"/predictions/*.csv 2>/dev/null | sed 's|^|  |' \
        || echo "  (none: has the training finished?)"
    exit 1
fi

# Was this trained by cross validation? The per-fold prediction files under
# predictions/cv say so on their own, so nothing has to be passed in. When they
# are there, every fold of every seed is one run and the tables pool all of
# them (5 seeds x 5 folds = 25 runs), which is what the paper reports. The
# per-seed files beside them are copies of each seed's best fold, so using
# those would hide the fold-to-fold spread and bias the mean upward.
#
# With no per-fold files, nothing below changes and the tables are built from
# the per-seed files exactly as before. POOL_CV=0 also keeps to the old way.
CV_GLOB="${CV_GLOB:-$FT_OUTPUT_DIR/predictions/cv/preds_ft_*${DATASET}*seed*_fold*.csv}"
cv_args=()
if [[ "${POOL_CV:-1}" == "1" ]] && compgen -G "$CV_GLOB" > /dev/null; then
    if python -u src/seed_tables.py --help 2>/dev/null | grep -q -- "--cv_finetuned"; then
        cv_args=(--cv_finetuned "$CV_GLOB")
        echo "Cross-validation files found: pooling every fold of every seed."
    else
        echo "Cross-validation files found, but src/seed_tables.py cannot pool them."
        echo "Replace it with the version that takes --cv_finetuned."
    fi
fi

mkdir -p tables
OUT_DIR="tables/${OUT_DIR:-tables$tag}"
python -u src/seed_tables.py \
    --finetuned "$FT_GLOB" \
    ${cv_args[@]+"${cv_args[@]}"} \
    --out_dir "$OUT_DIR" \
    --main_threshold "$MAIN_THRESHOLD" \
    --thresholds "$THRESHOLDS" \
    ${dataset_args[@]+"${dataset_args[@]}"}

echo
echo "Seed ranking: ${FT_OUTPUT_DIR}/results/seed_selection${tag}_${SELECT_METRIC}.csv"
echo "Best seed:    $FT_OUTPUT_DIR/best_model$tag.json"
echo "Tables:       $OUT_DIR/*.csv"
echo
