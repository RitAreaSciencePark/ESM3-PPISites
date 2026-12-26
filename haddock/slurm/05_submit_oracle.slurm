#!/bin/bash
#SBATCH --job-name=submit_oracle
#SBATCH --partition=THIN
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/haddock/submit_oracle_%j.out

# Submits the oracle protocol (02_oracle.slurm) as one array task per complex of haddock/complexes.tsv.
# Run it from the repository root, after haddock/slurm/01_chains.slurm:
#   sbatch haddock/slurm/05_submit_oracle.slurm
# An argument limits how many tasks run at the same time (default: 7).

PROTOCOL=oracle
SCRIPT=02_oracle.slurm
DEFAULT_CONCURRENT=7
source "$PWD/haddock/slurm/submit_array.sh"
