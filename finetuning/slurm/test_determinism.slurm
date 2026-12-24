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

# A copy of the configuration per replicate, with the epochs shortened and every
# row tagged <name>_detA or <name>_detB so the two copies cannot overwrite each other.
WORK_DIR=$(mktemp -d "$REPO_DIR/logs/finetuning/determinism_XXXXXX")
trap 'rm -rf "$WORK_DIR"; final_log' EXIT

rewrite_csv() {   # rewrite_csv SUFFIX OUTPUT_FILE
    awk -F, -v OFS=, -v epochs="$EPOCHS" -v suffix="$1" '
        function stem(path,   n, parts) {
            n = split(path, parts, "/"); sub(/\.csv$/, "", parts[n]); return parts[n]
        }
        NR == 1 { next }
        $1 ~ /^#/ || $1 == "" { next }
        {
            name = (NF >= 12 && $12 != "") ? $12 : stem($2)
            print $1, $2, $3, $4, $5, epochs, $7, $8, $9, $10, 0, name suffix
        }
    ' "$CSV_FILE" > "$2.rows"
    {
        echo "model,train_file,val_file,test_file,dataset_type,epochs,lr,wd,batch_size,gradient_batch,done,experiment_name"
        cat "$2.rows"
    } > "$2"
}

rewrite_csv _detA "$WORK_DIR/jobs_A.csv"
rewrite_csv _detB "$WORK_DIR/jobs_B.csv"
NAMES=$(cut -d, -f12 "$WORK_DIR/jobs_A.csv.rows" | sed 's/_detA$//')
echo "Experiments under test: $(echo $NAMES | tr '\n' ' ')"

for replicate in A B; do
    echo "----------------------------------------------"
    echo "Replicate $replicate"
    STAMP_DIR="$WORK_DIR/done" FT_OUTPUT_DIR="$TEST_OUTPUT_DIR" \
        bash "$REPO_DIR/finetuning/slurm/launch.slurm" "$WORK_DIR/jobs_$replicate.csv" "$SEED"
done

echo "----------------------------------------------"
FAILED=0
for name in $NAMES; do
    python -u src/compare_runs.py "$TEST_OUTPUT_DIR" "${name}_detA" "${name}_detB" \
        --seed "$SEED" || FAILED=1
done

if [[ $FAILED -ne 0 ]]; then
    echo "At least one experiment is not reproducible; the models are in $TEST_OUTPUT_DIR"
    exit 1
fi
echo "Every experiment reproduced itself exactly; $TEST_OUTPUT_DIR can be deleted"
