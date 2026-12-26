#!/bin/bash
#SBATCH --job-name=haddock_setup
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G   # the conda solver of haddock3 and its build dependencies
#SBATCH --time=01:00:00
#SBATCH --output=logs/haddock/log_setup_%j.out
#SBATCH --error=logs/haddock/log_setup_%j.err

# Step 0 (once, needs internet): creates the conda environment of the docking (conda_env of config/pipeline.json) with the
# packages of haddock/requirements.txt (haddock3, mdtraj, ...). The other slurm files of this folder call it when the environment is missing.
# Run it from the repository root: bash haddock/slurm/00_setup.slurm
# It stops before doing anything if something required is missing or the environment already exists.

set -e

echo "[BASH-INFO] setup started on $(hostname) at $(date)"

final_log() {   # also printed when the setup fails
  EXIT_CODE=$?
  echo "[BASH-INFO] setup finished in $SECONDS s | exit code $EXIT_CODE | $(date)"
}
trap final_log EXIT

REPO_DIR=$PWD   # slurm jobs are submitted from the repository root
[ "$(basename "$REPO_DIR")" = "ESM3-PPISites" ] && [ -e "$REPO_DIR/.git" ] || { echo "ERROR: run from the root of the ESM3-PPISites repository (where .git is)" >&2; exit 1; }
HADDOCK_DIR=$REPO_DIR/haddock
CONFIG_FILE=$HADDOCK_DIR/config/pipeline.json

get_config() {   # get_config KEY: prints the value (lists are space separated)
  jq -r --arg key "$1" '.[$key] // empty | if type == "array" then join(" ") else . end' "$CONFIG_FILE"
}

ERROR_FOUND=0
fail() { echo "ERROR: $1" >&2; ERROR_FOUND=1; }

command -v jq > /dev/null || { echo "setup aborted: jq is needed to read the config" >&2; exit 1; }
[ -f "$CONFIG_FILE" ] || { echo "setup aborted: config file missing: $CONFIG_FILE" >&2; exit 1; }
for KEY in conda_env python_version; do
  [ -n "$(get_config $KEY)" ] || fail "config key missing: $KEY"
done
[ -f "$HADDOCK_DIR/requirements.txt" ] || fail "haddock/requirements.txt not found"

# conda: remember where conda.sh is, the compute nodes do not have conda in their PATH
CONDA_SH_VALUE=$(grep '^CONDA_SH=' "$REPO_DIR/.env" 2>/dev/null | cut -d= -f2-)
if [ -z "$CONDA_SH_VALUE" ]; then
  command -v conda > /dev/null || fail "conda not found: set CONDA_SH in .env or run this on a node with conda"
  [ "$ERROR_FOUND" -eq 0 ] && CONDA_SH_VALUE=$(conda info --base)/etc/profile.d/conda.sh
fi
[ "$ERROR_FOUND" -ne 0 ] || [ -f "$CONDA_SH_VALUE" ] || fail "CONDA_SH does not point to a file: $CONDA_SH_VALUE"
[ "$ERROR_FOUND" -eq 0 ] || { echo "setup aborted: fix the errors above" >&2; exit 1; }

CONDA_SH=$CONDA_SH_VALUE
grep -q '^CONDA_SH=' "$REPO_DIR/.env" 2>/dev/null || echo "CONDA_SH=$CONDA_SH" >> "$REPO_DIR/.env"
source "$CONDA_SH"

CONDA_ENV=$(get_config conda_env)
conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV" && { echo "ERROR: environment $CONDA_ENV already exists: remove it (conda env remove -n $CONDA_ENV) to reinstall" >&2; exit 1; }

# mdtraj comes from conda-forge (pip may not build it); haddock3 is built by pip (it needs a C/Fortran toolchain for CNS)
conda create -y -n "$CONDA_ENV" -c conda-forge python="$(get_config python_version)" mdtraj
conda activate "$CONDA_ENV"
pip install -q -r "$HADDOCK_DIR/requirements.txt"

python -c "import Bio, mdtraj, pandas, yaml; print('env ok')"
haddock3 --version
