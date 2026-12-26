#!/bin/bash
#SBATCH --job-name=submit_ab-initio
#SBATCH --partition=THIN
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/haddock/submit_ab-initio_%j.out

# Submits the ab-initio protocol (03_ab_initio.slurm) as one array task per complex of haddock/complexes.tsv.
# Run it from the repository root, after haddock/slurm/01_chains.slurm:
#   sbatch haddock/slurm/06_submit_ab_initio.slurm
# An argument limits how many tasks run at the same time (default: 3).

PROTOCOL=ab-initio
SCRIPT=03_ab_initio.slurm
DEFAULT_CONCURRENT=3
source "$PWD/haddock/slurm/submit_array.sh"
