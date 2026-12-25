#!/bin/bash
#SBATCH --job-name=haddock_oracle
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=40G
#SBATCH --time=30:00:00
#SBATCH --array=0-13%7
#SBATCH --output=logs/haddock/oracle_%A_%a.out
#SBATCH --error=logs/haddock/oracle_%A_%a.err

# Step 2: oracle HADDOCK3 docking of the complexes of haddock/complexes.tsv (step 1): the unbound receptor and ligand are
# docked with restraints from the contacts of the bound complex (scripts/oracle_dock.py). One job per complex, with its
# logs in logs/haddock/<complex>_oracle/ (<complex> is the id with the colon replaced by a dash: 1ZHH_A:B -> 1ZHH_A-B).
# Run it from the repository root:
#   sbatch haddock/slurm/02_oracle.slurm                          one array task per complex of complexes.tsv
#   sbatch --export=ALL,ONLY_COMPLEX=1ZHH_A:B --array=0 haddock/slurm/02_oracle.slurm   just that complex
# Runs and tables: haddock/runs/<complex>_oracle/ (git-ignored).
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

# the complex of this array task, or the one named in ONLY_COMPLEX
COMPLEXES_COUNT=$(tail -n +2 "$COMPLEXES_TSV" | wc -l)
[ "${SLURM_ARRAY_TASK_ID:-0}" -lt "$COMPLEXES_COUNT" ] || { echo "no complex for array index ${SLURM_ARRAY_TASK_ID:-0} ($COMPLEXES_COUNT in $COMPLEXES_TSV)"; exit 0; }
COMPLEX_ID=${ONLY_COMPLEX:-$(tail -n +2 "$COMPLEXES_TSV" | cut -f1 | sed -n "$((${SLURM_ARRAY_TASK_ID:-0} + 1))p")}

echo "[SLURM-INFO] $SLURM_JOB_NAME started: job $SLURM_JOB_ID on $(hostname) at $(date)"

final_log() {   # also printed when a step fails
  EXIT_CODE=$?
  MAX_MEMORY=$(sstat -j "${SLURM_JOB_ID}.batch" --noheader --format=MaxRSS 2>/dev/null | tr -d ' ')
  echo "[SLURM-INFO] $SLURM_JOB_NAME finished in $SECONDS s | max memory ${MAX_MEMORY:-n/a} | exit code $EXIT_CODE | $(date)"
}
trap final_log EXIT

env_ready || { echo "ERROR: environment $CONDA_ENV missing: run bash haddock/slurm/02_oracle.slurm ; install it with: bash haddock/slurm/00_setup.slurm" >&2; exit 1; }
source "$REPO_DIR/.env"   # CONDA_SH
source "$CONDA_SH"
conda activate "$CONDA_ENV"
command -v haddock3 > /dev/null || { echo "ERROR: haddock3 not found in the environment $CONDA_ENV" >&2; exit 1; }
export PYTHONPATH=$HADDOCK_DIR   # structure_utils package

python $HADDOCK_DIR/scripts/oracle_dock.py --complex "$COMPLEX_ID" --complexes $COMPLEXES_TSV \
  --chains-dir $HADDOCK_DIR/chains --output-dir $HADDOCK_DIR/runs --seed $(get_config seed) \
  --cutoff-nm $(get_config contact_cutoff_nm) --distance $(get_config restraint_distance) \
  --module-params "$(jq -c '.oracle_module_params' "$CONFIG_FILE")"
