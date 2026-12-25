#!/bin/bash
#SBATCH --job-name=haddock_chains
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/haddock/log_chains_%j.out
#SBATCH --error=logs/haddock/log_chains_%j.err

# Step 1: selects the DB5.5 complexes to dock and copies their PDB chains into one folder.
#   1. select_complexes.py: strict heterodimers (one chain per side) without hits of the tools of config/pipeline.json
#      in the chosen training sets (data_preprocessing/removed_ids/DB5.5_removed.tsv), of the chosen difficulties
#      -> haddock/complexes.tsv (bound and unbound chain files of the receptor and the ligand of every case)
#   2. migrate_chains.py: copies those chain files from data_preprocessing/db55_structures/chains (step 06 of the
#      preprocessing) -> haddock/chains/ (git-ignored; files shared by several cases are copied once)
# Run it from the repository root: sbatch haddock/slurm/01_chains.slurm (mkdir -p logs/haddock first).
#
# CLI syntax:
#   select_complexes.py --removed TSV --table TSV --case-chains TSV --chain-pairs TSV --preproc-config JSON
#                       --tools T [T ...] --train-sets S [S ...] --tm-rule both|either --difficulties D [D ...] --output TSV
#   migrate_chains.py --complexes TSV --source-dir DIR --output-dir DIR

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
HADDOCK_DIR=$REPO_DIR/haddock
CONFIG_FILE=$HADDOCK_DIR/config/pipeline.json

get_config() {   # get_config KEY: prints the value (lists are space separated)
  jq -r --arg key "$1" '.[$key] // empty | if type == "array" then join(" ") else . end' "$CONFIG_FILE"
}

SCRIPTS_DIR=$HADDOCK_DIR/scripts
mapfile -t DIFFICULTIES < <(jq -r '.difficulties[]' "$CONFIG_FILE")   # one per line: they may contain spaces
PREPROC_DIR=$REPO_DIR/$(get_config preprocessing_dir)
STRUCTURES_DIR=$PREPROC_DIR/db55_structures
COMPLEXES_TSV=$HADDOCK_DIR/complexes.tsv
CHAINS_DIR=$HADDOCK_DIR/chains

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
ensure_env
source "$REPO_DIR/.env"   # CONDA_SH
source "$CONDA_SH"
conda activate "$CONDA_ENV"

[ -f "$STRUCTURES_DIR/case_chains.tsv" ] || { echo "ERROR: $STRUCTURES_DIR/case_chains.tsv missing: run data_preprocessing/slurm/06_db55_table.slurm first" >&2; exit 1; }
[ -f "$PREPROC_DIR/removed_ids/DB5.5_removed.tsv" ] || { echo "ERROR: DB5.5_removed.tsv missing: run data_preprocessing/slurm/07_db55_filter.slurm first" >&2; exit 1; }
[ -f "$PREPROC_DIR/initial_dataset/DB5.5_heterodimers.tsv" ] || { echo "ERROR: $PREPROC_DIR/initial_dataset/DB5.5_heterodimers.tsv missing: run data_preprocessing/slurm/06_db55_table.slurm first" >&2; exit 1; }
[ -f "$STRUCTURES_DIR/alignment/chain_pairs.tsv" ] || { echo "ERROR: $STRUCTURES_DIR/alignment/chain_pairs.tsv missing: run data_preprocessing/slurm/06_db55_table.slurm first" >&2; exit 1; }
# the chain PDBs themselves; migrate_chains.py names the missing ones file by file
[ -d "$STRUCTURES_DIR/chains" ] && [ -n "$(ls -A "$STRUCTURES_DIR/chains" 2>/dev/null)" ] || { echo "ERROR: no chain PDB files in $STRUCTURES_DIR/chains: run data_preprocessing/slurm/06_db55_table.slurm first" >&2; exit 1; }

python $SCRIPTS_DIR/select_complexes.py \
  --removed $PREPROC_DIR/removed_ids/DB5.5_removed.tsv \
  --table $PREPROC_DIR/initial_dataset/DB5.5_heterodimers.tsv \
  --case-chains $STRUCTURES_DIR/case_chains.tsv \
  --chain-pairs $STRUCTURES_DIR/alignment/chain_pairs.tsv \
  --preproc-config $PREPROC_DIR/config/pipeline.json \
  --tools $(get_config tools) --train-sets $(get_config train_sets) \
  --tm-rule $(get_config tm_rule) --difficulties "${DIFFICULTIES[@]}" \
  --output $COMPLEXES_TSV

python $SCRIPTS_DIR/migrate_chains.py --complexes $COMPLEXES_TSV \
  --source-dir $STRUCTURES_DIR/chains --output-dir $CHAINS_DIR

# One convention for every protocol: receptor chain Z, ligand chain W, unbound chains renumbered
# onto the bound complex, so restraints taken from the bound complex apply to the partners unchanged.
python $SCRIPTS_DIR/standardize_chains.py --complexes $COMPLEXES_TSV \
  --chains-dir $CHAINS_DIR --output-dir $CHAINS_DIR
