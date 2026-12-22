#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=H100
#SBATCH --gres=gpu:H100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=14:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/Final_training_H100_seed_%a_%A.out

# -----------------------------------------------------------------------------
# One seed per array task, so the five trainings run in parallel and each keeps
# your original 14h walltime instead of sharing it.
#
#   mkdir -p logs/final/re2 logs/done     # the --output directory must exist
#   sbatch launch.sh                        all five seeds, train_jobs.csv
#   sbatch launch.sh other_jobs.csv         another configuration file
#   sbatch --array=2 launch.sh              just SEEDS[2], i.e. seed 44
#   ./launch.sh 42                          outside SLURM, one seed
#   ./launch.sh other_jobs.csv 42           that file, one seed
#
# The configuration file is the first argument when it ends in .csv, else
# train_jobs.csv; CSV_FILE=<path> works too. A row whose val_file cell is empty
# is trained with cross validation on its train_file (see --folds).
#
# A row may carry a twelfth cell, experiment_name. When it is filled in, that
# name is what every output is tagged with, instead of the training file's
# name, so one training set used against two test sets no longer collides.
# Left empty, the naming is exactly as it was.
#
# Then:
#   ./run_statistics.sh <experiment_name>
# -----------------------------------------------------------------------------

# -----------------------------
# Working directory
# -----------------------------
# Quoted, with a fallback that actually fires: an unquoted `cd $SLURM_SUBMIT_DIR`
# becomes a bare `cd` when the variable is empty, which silently lands in $HOME.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]] && cd "$SLURM_SUBMIT_DIR"; then
    :
else
    cd "$(dirname "$0")" || { echo "Cannot reach the script directory"; exit 1; }
fi
WORKDIR="$(pwd)"
echo "Working directory: $WORKDIR"

# train_finetuning.py resolves `src.*` against its own directory, so this is
# belt and braces rather than strictly needed.
export PYTHONPATH="$WORKDIR${PYTHONPATH:+:$PYTHONPATH}"

# -----------------------------
# Preflight: every module the run imports must be present
# -----------------------------
missing=()
[[ -f train_finetuning.py ]] || missing+=("train_finetuning.py")
for mod in models data_utils dataset_class evaluation prediction_io ppi_metrics; do
    [[ -f "src/$mod.py" ]] || missing+=("src/$mod.py")
done
if (( ${#missing[@]} )); then
    echo "Missing in $WORKDIR:"
    printf '     %s\n' "${missing[@]}"
    echo "   src/ currently holds:"
    ls src/*.py 2>/dev/null | sed 's|^|     |' || echo "     (no src/ directory)"
    echo
    echo "   If your own modules (models.py, data_utils.py, dataset_class.py) are the"
    echo "   ones missing, the src/ folder was replaced instead of merged. Copy the"
    echo "   three new files into your existing src/ rather than copying the folder:"
    echo "     cp <new>/src/evaluation.py <new>/src/prediction_io.py <new>/src/ppi_metrics.py src/"
    exit 1
fi
echo "Preflight OK: train_finetuning.py and all six src modules present"

source ../ppi_h100/bin/activate

# --- ADD THIS LINE ---
echo "Bash check: PYTORCH_ALLOC_CONF is set to: $PYTORCH_ALLOC_CONF"

# -----------------------------
# Seed selection
# -----------------------------
SEEDS=(42 43 44 45 46)

# The configuration file comes first when it is one: ./launch.sh jobs.csv 43
CSV_FILE="${CSV_FILE:-train_jobs.csv}"
if [[ -n "${1:-}" && ( -f "$1" || "$1" == *.csv ) ]]; then
    CSV_FILE="$1"
    shift
fi
if [[ ! -f "$CSV_FILE" ]]; then
    echo "No configuration file at $CSV_FILE"
    echo "Pass one as the first argument: ./launch.sh <jobs>.csv [SEED]"
    exit 1
fi
echo "Configuration: $CSV_FILE"

if [[ -n "${1:-}" ]]; then
    SEED="$1"                                   # explicit: ./launch.sh 43
elif [[ -n "$SLURM_ARRAY_TASK_ID" ]]; then
    SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"       # one seed per array task
else
    SEED="${SEEDS[0]}"
fi

if [[ -z "$SEED" ]]; then
    echo "No seed for array index '$SLURM_ARRAY_TASK_ID' (SEEDS has ${#SEEDS[@]} entries)"
    exit 1
fi
echo "Seed for this task: $SEED"

# -----------------------------
# CSV configuration
# -----------------------------
STAMP_DIR="logs/done"
mkdir -p "$STAMP_DIR"

tail -n +2 "$CSV_FILE" | tr -d '\r' | while IFS=, read -r model train_file val_file test_file dataset_type epochs lr wd batch_size gradient_batch done_flag experiment_name
do
    # Skip commented or empty string lines
    if [[ "$model" == \#* ]] || [[ -z "$model" ]]; then
        continue
    fi

    # Skip rows marked done in the CSV (all seeds)
    if [[ "$done_flag" == "1" ]]; then
        echo "Skipping $model (marked done in $CSV_FILE)"
        continue
    fi

    # An absent twelfth column leaves this unset under `set -u`-style use.
    experiment_name="${experiment_name:-}"

    # Skip this row if this seed already finished it.
    # experiment_name is part of the key: without it two rows that differ only
    # by the name they write under would share a stamp, and the second would be
    # skipped as already done.
    # With the cell empty the key is byte-for-byte the old one, so rows you have
    # already finished are still recognised and not retrained.
    key_input=$(printf '%s|%s|%s|%s|%s|%s|%s|%s|%s|%s' \
        "$CSV_FILE" "$model" "$train_file" "$val_file" "$test_file" "$dataset_type" \
        "$epochs" "$lr" "$wd" "$batch_size")
    if [[ -n "${experiment_name// }" ]]; then
        key_input="$key_input|$experiment_name"
    fi
    row_key=$(printf '%s' "$key_input" | md5sum | cut -d' ' -f1)
    stamp="$STAMP_DIR/${row_key}_seed${SEED}.done"
    if [[ -f "$stamp" ]]; then
        echo "Skipping $model seed $SEED (already done: $stamp)"
        continue
    fi

    echo "Starting training for $model seed $SEED at $(date) "
    # --- DEBUGGING PRINTS ---
    echo "   [DEBUG] model: $model"
    echo "   [DEBUG] train_file: $train_file"
    if [[ -z "${val_file// }" ]]; then
        echo "   [DEBUG] val_file: (empty) -> cross validation on the training file"
    else
        echo "   [DEBUG] val_file: $val_file"
    fi
    echo "   [DEBUG] test_file: $test_file"
    echo "   [DEBUG] dataset: $dataset_type"
    echo "   [DEBUG] epochs: $epochs"
    echo "   [DEBUG] lr: $lr"
    echo "   [DEBUG] seed: $SEED"
    if [[ -n "${experiment_name// }" ]]; then
        echo "   [DEBUG] experiment: $experiment_name"
    else
        echo "   [DEBUG] experiment: (empty) -> named after the training file"
    fi
    # ------------------------

    # Passed on only when the cell is filled in, so an old config behaves
    # exactly as it did before.
    exp_args=()
    if [[ -n "${experiment_name// }" ]]; then
        exp_args=(--experiment_name "$experiment_name")
    fi

    OUTPUT_DIR="results_finetuning/"
    mkdir -p "$OUTPUT_DIR"

    # -----------------------------
    # Run Python training script
    # -----------------------------

    python -u train_finetuning.py \
        --model_name "$model" \
        --train_file "$train_file" \
        --val_file "$val_file" \
        --test_file "$test_file" \
        --dataset_type "$dataset_type" \
        --output_dir "$OUTPUT_DIR" \
        --num_train_epochs "$epochs" \
        --batch_size "$batch_size" \
        --gradient_batch "$gradient_batch" \
        --weight_decay "$wd" \
        --lr "$lr" \
        ${exp_args[@]+"${exp_args[@]}"} \
        --seeds "$SEED"

    # Check success and record completion for this (row, seed)
    if [[ $? -eq 0 ]]; then
        echo "Completed training for $model seed $SEED (lr=$lr, wd=$wd, bs=$batch_size, grad_bs=$gradient_batch) successfully at $(date)"
        printf 'model=%s\ntrain=%s\nval=%s\ntest=%s\nexperiment=%s\nseed=%s\nfinished=%s\n' \
            "$model" "$train_file" "$val_file" "$test_file" "$experiment_name" "$SEED" "$(date -Is)" > "$stamp"
    else
        echo "Training failed for $model seed $SEED (lr=$lr, wd=$wd, bs=$batch_size, grad_bs=$gradient_batch) — not marking as done"
    fi

    echo "----------------------------------------------"
done

echo "Seed $SEED completed at $(date)"
