#!/bin/bash
#SBATCH --job-name=ab-initio
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=45G
#SBATCH --time=30:00:00
#SBATCH --output=logs/haddock/ab-initio_%A_%a.out
#SBATCH --error=logs/haddock/ab-initio_%A_%a.err

# Step 3: ab-initio HADDOCK3 docking of the complexes of haddock/complexes.tsv (step 1): the unbound receptor and ligand are
# docked without information about the interface (scripts/ab_initio_dock.py), with the resources of the old ab-initio jobs.
# One array task per complex, at most MAX_CONCURRENT at the same time so as not to clog the cluster. The logs of every complex
# are in logs/haddock/<complex>_ab-initio/ (<complex> is the id with the colon replaced by a dash: 1ZHH_A:B -> 1ZHH_A-B).
# Run it from the repository root:
#   bash haddock/slurm/03_ab_initio.slurm            submits the array of all the complexes of complexes.tsv
#   bash haddock/slurm/03_ab_initio.slurm 1ZHH_A:B   submits one task, for that complex
# The tasks run this same file. Runs and tables: haddock/runs/<complex>_ab-initio/ (git-ignored).
# The conda environment of config/pipeline.json is installed (haddock/slurm/00_setup.slurm) when missing, from the login node.
#
# CLI syntax:
#   ab_initio_dock.py --complex ID --complexes TSV --chains-dir DIR --output-dir DIR --seed N --module-params JSON

set -e

MAX_CONCURRENT=3   # array tasks running at the same time

REPO_DIR=$PWD   # slurm jobs are submitted from the repository root
[ "$(basename "$REPO_DIR")" = "ESM3-PPISites" ] && [ -e "$REPO_DIR/.git" ] || { echo "ERROR: run from the root of the ESM3-PPISites repository (where .git is)" >&2; exit 1; }
HADDOCK_DIR=$REPO_DIR/haddock
CONFIG_FILE=$HADDOCK_DIR/config/pipeline.json
COMPLEXES_TSV=$HADDOCK_DIR/complexes.tsv

get_config() {   # get_config KEY: prints the value (lists are space separated)
  jq -r --arg key "$1" '.[$key] // empty | if type == "array" then join(" ") else . end' "$CONFIG_FILE"
}

CONDA_ENV=$(get_config conda_env)
env_ready() {   # true when .env knows conda.sh and the environment exists
  local conda_sh
  conda_sh=$(grep '^CONDA_SH=' "$REPO_DIR/.env" 2>/dev/null | cut -d= -f2-)
  [[ -n "$conda_sh" && -f "$conda_sh" ]] && source "$conda_sh" \
    && conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"
}
ensure_env() {   # install the environment with 00_setup.slurm when it is missing
  if ! env_ready; then
    echo "Environment $CONDA_ENV not found: running haddock/slurm/00_setup.slurm"
    (cd "$REPO_DIR" && bash "$HADDOCK_DIR/slurm/00_setup.slurm")
    env_ready || { echo "ERROR: environment $CONDA_ENV still missing after the setup" >&2; exit 1; }
  fi
}

# not inside a job: install the environment when missing, then submit the array (one task per complex, MAX_CONCURRENT at a time)
if [ -z "$SLURM_JOB_ID" ]; then
  ensure_env
  [ -f "$COMPLEXES_TSV" ] || { echo "ERROR: $COMPLEXES_TSV missing: run haddock/slurm/01_chains.slurm first" >&2; exit 1; }
  if [ -n "$1" ]; then COMPLEX_COUNT=1; else COMPLEX_COUNT=$(tail -n +2 "$COMPLEXES_TSV" | wc -l); fi
  mkdir -p logs/haddock
  sbatch --array="0-$((COMPLEX_COUNT - 1))%$MAX_CONCURRENT" --export="ALL,ONLY_COMPLEX=$1" "$0"
  exit 0
fi

# inside a task: the complex is the argument given at submission, else the row of the array index
COMPLEX_ID=${ONLY_COMPLEX:-$(tail -n +2 "$COMPLEXES_TSV" | cut -f1 | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")}
[ -n "$COMPLEX_ID" ] || { echo "ERROR: no complex for array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
LOG_DIR=$REPO_DIR/logs/haddock/${COMPLEX_ID//:/-}_ab-initio
mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/log_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" 2> "$LOG_DIR/log_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"

echo "[SLURM-INFO] $SLURM_JOB_NAME $COMPLEX_ID started: job $SLURM_JOB_ID on $(hostname) at $(date)"

final_log() {   # also printed when a step fails
  EXIT_CODE=$?
  MAX_MEMORY=$(sstat -j "${SLURM_JOB_ID}.batch" --noheader --format=MaxRSS 2>/dev/null | tr -d ' ')
  echo "[SLURM-INFO] $SLURM_JOB_NAME $COMPLEX_ID finished in $SECONDS s | max memory ${MAX_MEMORY:-n/a} | exit code $EXIT_CODE | $(date)"
}
trap final_log EXIT

env_ready || { echo "ERROR: environment $CONDA_ENV missing: run bash haddock/slurm/03_ab_initio.slurm on the login node (it installs it)" >&2; exit 1; }
source "$REPO_DIR/.env"   # CONDA_SH
source "$CONDA_SH"
conda activate "$CONDA_ENV"
command -v haddock3 > /dev/null || { echo "ERROR: haddock3 not found in the environment $CONDA_ENV" >&2; exit 1; }
export PYTHONPATH=$HADDOCK_DIR   # structure_utils package

python $HADDOCK_DIR/scripts/ab_initio_dock.py --complex "$COMPLEX_ID" --complexes $COMPLEXES_TSV \
  --chains-dir $HADDOCK_DIR/chains --output-dir $HADDOCK_DIR/runs --seed $(get_config seed) \
  --module-params "$(jq -c '.ab_initio_module_params' "$CONFIG_FILE")"
