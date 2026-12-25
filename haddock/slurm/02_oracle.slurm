#!/bin/bash
#SBATCH --job-name=haddock_oracle
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=40G
#SBATCH --time=30:00:00
#SBATCH --output=logs/haddock/oracle_%j.out
#SBATCH --error=logs/haddock/oracle_%j.err

# Step 2: oracle HADDOCK3 docking of the complexes of haddock/complexes.tsv (step 1): the unbound receptor and ligand are
# docked with restraints from the contacts of the bound complex (scripts/oracle_dock.py). One job per complex, with its
# logs in logs/haddock/<complex>_oracle/ (<complex> is the id with the colon replaced by a dash: 1ZHH_A:B -> 1ZHH_A-B).
# Run it from the repository root:
#   bash haddock/slurm/02_oracle.slurm            submits one job per complex of complexes.tsv
#   bash haddock/slurm/02_oracle.slurm 1ZHH_A:B   submits one job, for that complex
# The jobs run this same file (the complex id is its argument). Runs and tables: haddock/runs/<complex>_oracle/ (git-ignored).
# The conda environment of config/pipeline.json is installed (haddock/slurm/00_setup.slurm) when missing, from the login node.
#
# CLI syntax:
#   oracle_dock.py --complex ID --complexes TSV --chains-dir DIR --output-dir DIR --seed N --cutoff-nm X
#                  --distance DIST LOWER UPPER --module-params JSON

set -e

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

# not inside a job: install the environment when missing, then submit one job per complex, with its own log folder
if [ -z "$SLURM_JOB_ID" ]; then
  ensure_env
  [ -f "$COMPLEXES_TSV" ] || { echo "ERROR: $COMPLEXES_TSV missing: run haddock/slurm/01_chains.slurm first" >&2; exit 1; }
  if [ -n "$1" ]; then COMPLEX_IDS=$1; else COMPLEX_IDS=$(tail -n +2 "$COMPLEXES_TSV" | cut -f1); fi
  for COMPLEX_ID in $COMPLEX_IDS; do
    LOG_DIR=logs/haddock/${COMPLEX_ID//:/-}_oracle
    mkdir -p "$LOG_DIR"
    sbatch --job-name="${COMPLEX_ID//:/-}_oracle" --output="$LOG_DIR/log_%j.out" --error="$LOG_DIR/log_%j.err" "$0" "$COMPLEX_ID"
  done
  exit 0
fi

COMPLEX_ID=${1:?complex id missing: bash haddock/slurm/02_oracle.slurm <complex id>}

echo "[SLURM-INFO] $SLURM_JOB_NAME started: job $SLURM_JOB_ID on $(hostname) at $(date)"

final_log() {   # also printed when a step fails
  EXIT_CODE=$?
  MAX_MEMORY=$(sstat -j "${SLURM_JOB_ID}.batch" --noheader --format=MaxRSS 2>/dev/null | tr -d ' ')
  echo "[SLURM-INFO] $SLURM_JOB_NAME finished in $SECONDS s | max memory ${MAX_MEMORY:-n/a} | exit code $EXIT_CODE | $(date)"
}
trap final_log EXIT

env_ready || { echo "ERROR: environment $CONDA_ENV missing: run bash haddock/slurm/02_oracle.slurm on the login node (it installs it)" >&2; exit 1; }
source "$REPO_DIR/.env"   # CONDA_SH
source "$CONDA_SH"
conda activate "$CONDA_ENV"
command -v haddock3 > /dev/null || { echo "ERROR: haddock3 not found in the environment $CONDA_ENV" >&2; exit 1; }
export PYTHONPATH=$HADDOCK_DIR   # structure_utils package

python $HADDOCK_DIR/scripts/oracle_dock.py --complex "$COMPLEX_ID" --complexes $COMPLEXES_TSV \
  --chains-dir $HADDOCK_DIR/chains --output-dir $HADDOCK_DIR/runs --seed $(get_config seed) \
  --cutoff-nm $(get_config contact_cutoff_nm) --distance $(get_config restraint_distance) \
  --module-params "$(jq -c '.oracle_module_params' "$CONFIG_FILE")"
