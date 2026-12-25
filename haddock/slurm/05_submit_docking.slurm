#!/bin/bash
#SBATCH --job-name=submit_docking
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/haddock/submit_docking_%j.out

# Submits one docking protocol as an array of exactly as many tasks as there are complexes in
# haddock/complexes.tsv (step 1), so no task ever starts without a complex to dock. The array
# size is only known after step 1 has run, which is why a job, and not the file itself, submits
# it. Run it from the repository root, after haddock/slurm/01_chains.slurm:
#   sbatch haddock/slurm/05_submit_docking.slurm oracle
#   sbatch haddock/slurm/05_submit_docking.slurm ab-initio
#   sbatch haddock/slurm/05_submit_docking.slurm interface-air
# A second argument limits how many tasks run at the same time (default: the value below).

set -euo pipefail

PROTOCOL=${1:?protocol missing: oracle, ab-initio or interface-air}
REPO_DIR=$PWD
[ "$(basename "$REPO_DIR")" = "ESM3-PPISites" ] && [ -e "$REPO_DIR/.git" ] || { echo "ERROR: run from the root of the ESM3-PPISites repository (where .git is)" >&2; exit 1; }
COMPLEXES_TSV=$REPO_DIR/haddock/complexes.tsv

case "$PROTOCOL" in
  oracle)         SCRIPT=02_oracle.slurm;        DEFAULT_CONCURRENT=7 ;;
  ab-initio)      SCRIPT=03_ab_initio.slurm;     DEFAULT_CONCURRENT=3 ;;
  interface-air)  SCRIPT=04_interface_air.slurm; DEFAULT_CONCURRENT=4 ;;
  *) echo "ERROR: unknown protocol '$PROTOCOL' (oracle, ab-initio, interface-air)" >&2; exit 1 ;;
esac
CONCURRENT=${2:-$DEFAULT_CONCURRENT}

[ -f "$COMPLEXES_TSV" ] || { echo "ERROR: $COMPLEXES_TSV missing: run haddock/slurm/01_chains.slurm first" >&2; exit 1; }
COUNT=$(tail -n +2 "$COMPLEXES_TSV" | grep -c .)
[ "$COUNT" -gt 0 ] || { echo "ERROR: no complex in $COMPLEXES_TSV" >&2; exit 1; }

mkdir -p logs/haddock
echo "submitting $PROTOCOL for $COUNT complex(es), $CONCURRENT at a time"
sbatch --array="0-$((COUNT - 1))%${CONCURRENT}" "$REPO_DIR/haddock/slurm/$SCRIPT"
