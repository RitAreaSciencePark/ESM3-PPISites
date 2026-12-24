#!/bin/bash
#SBATCH --job-name=test_determinism
#SBATCH --partition=H100
#SBATCH --gres=gpu:H100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --output=logs/finetuning/test_determinism_%j.out

set -euo pipefail

# Run it from the repository root: sbatch finetuning/slurm/test_determinism.slurm [seed]
# Trains every row of the configuration file twice with the same seed and compares
# the two copies. SEED, EPOCHS and CSV_FILE can be set in the environment.
echo "[SLURM-INFO] $SLURM_JOB_NAME started: job $SLURM_JOB_ID on $(hostname) at $(date)"

final_log() {   # also printed when a step fails, so it reads $? before anything else
  EXIT_CODE=$?
  MAX_MEMORY=$(sstat -j "${SLURM_JOB_ID}.batch" --noheader --format=MaxRSS 2>/dev/null | tr -d ' ')
  echo "[SLURM-INFO] $SLURM_JOB_NAME finished in $SECONDS s | max memory ${MAX_MEMORY:-n/a} | exit code $EXIT_CODE | $(date)"
  exit $EXIT_CODE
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

SEED="${1:-${SEED:-42}}"
EPOCHS="${EPOCHS:-2}"   # ~15 min per epoch over the two training sets, and determinism
                        # either holds from the first steps or it does not
CSV_FILE="${CSV_FILE:-train_jobs.csv}"
TEST_OUTPUT_DIR="${TEST_OUTPUT_DIR:-results_determinism}"
[[ -f "$CSV_FILE" ]] || { echo "ERROR: no configuration file at $(pwd)/$CSV_FILE" >&2; exit 1; }
[[ -f src/compare_runs.py ]] || { echo "ERROR: src/compare_runs.py is missing" >&2; exit 1; }
echo "Seed $SEED, $EPOCHS epoch(s) per run, configuration $CSV_FILE"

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

NAMES=()
while IFS=, read -r model train_file val_file test_file dataset_type epochs lr wd \
                   batch_size gradient_batch done_flag experiment_name; do
    [[ "$model" == \#* || -z "$model" ]] && continue
    name="${experiment_name:-}"
    if [[ -z "${name// }" ]]; then
        name=$(basename "$train_file" .csv)
    fi
    NAMES+=("$name")
    for replicate in detA detB; do
        echo "----------------------------------------------"
        echo "$name, replicate $replicate, seed $SEED, at $(date)"
        python -u train_finetuning.py \
            --model_name "$model" \
            --train_file "$train_file" \
            --val_file "$val_file" \
            --test_file "$test_file" \
            --dataset_type "$dataset_type" \
            --output_dir "$TEST_OUTPUT_DIR" \
            --num_train_epochs "$EPOCHS" \
            --batch_size "$batch_size" \
            --gradient_batch "$gradient_batch" \
            --weight_decay "$wd" \
            --lr "$lr" \
            --experiment_name "${name}_${replicate}" \
            --seeds "$SEED"
    done
done < <(tail -n +2 "$CSV_FILE" | tr -d '\r')

echo "----------------------------------------------"
FAILED=0
for name in "${NAMES[@]}"; do
    python -u src/compare_runs.py "$TEST_OUTPUT_DIR" "${name}_detA" "${name}_detB" \
        --seed "$SEED" || FAILED=1
done

if [[ $FAILED -ne 0 ]]; then
    echo "At least one experiment is not reproducible; the models are in $TEST_OUTPUT_DIR"
    exit 1
fi
echo "Every experiment reproduced itself exactly; $TEST_OUTPUT_DIR can be deleted"
