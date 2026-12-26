#!/bin/bash
# Shared body of the per-protocol submitters (05, 06, 07): sourced, not run.
#
# Submits one docking protocol as an array of exactly as many tasks as there are complexes in
# haddock/complexes.tsv (step 1), so no task ever starts without a complex to dock. The array
# size is only known after step 1 has run, which is why a job, and not the file itself, submits
# it. The caller sets PROTOCOL, SCRIPT and DEFAULT_CONCURRENT; the first argument of the
# submitter overrides how many tasks run at the same time.

set -euo pipefail

CONCURRENT=${1:-$DEFAULT_CONCURRENT}
REPO_DIR=$PWD   # slurm jobs are submitted from the repository root
[ "$(basename "$REPO_DIR")" = "ESM3-PPISites" ] && [ -e "$REPO_DIR/.git" ] || { echo "ERROR: run from the root of the ESM3-PPISites repository (where .git is)" >&2; exit 1; }
COMPLEXES_TSV=$REPO_DIR/haddock/complexes.tsv

[ -f "$COMPLEXES_TSV" ] || { echo "ERROR: $COMPLEXES_TSV missing: run haddock/slurm/01_chains.slurm first" >&2; exit 1; }
COUNT=$(tail -n +2 "$COMPLEXES_TSV" | grep -c .)
[ "$COUNT" -gt 0 ] || { echo "ERROR: no complex in $COMPLEXES_TSV" >&2; exit 1; }

mkdir -p logs/haddock
echo "submitting $PROTOCOL for $COUNT complex(es), $CONCURRENT at a time"
sbatch --array="0-$((COUNT - 1))%${CONCURRENT}" "$REPO_DIR/haddock/slurm/$SCRIPT"
