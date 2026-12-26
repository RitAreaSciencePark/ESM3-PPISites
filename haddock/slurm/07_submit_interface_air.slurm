#!/bin/bash
#SBATCH --job-name=submit_interface-air
#SBATCH --partition=THIN
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/haddock/submit_interface-air_%j.out

# Submits the interface-air protocol (04_interface_air.slurm) as one array task per complex of haddock/complexes.tsv.
# Run it from the repository root, after haddock/slurm/01_chains.slurm:
#   sbatch haddock/slurm/07_submit_interface_air.slurm
# An argument limits how many tasks run at the same time (default: 4).

PROTOCOL=interface-air
SCRIPT=04_interface_air.slurm
DEFAULT_CONCURRENT=4
source "$PWD/haddock/slurm/submit_array.sh"
