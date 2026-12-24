#!/usr/bin/env python3
"""Compare two training runs of the same seed, to confirm the training is deterministic.

    python src/compare_runs.py <results_dir> <name_a> <name_b> --seed 42

Compares, for that seed, the saved weights, the test predictions and the
per-epoch training metrics of the two experiment names. Exits 0 when every
pair is identical, 1 otherwise.
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch


def load_weights(results_dir: str, name: str, seed: int) -> Dict[str, torch.Tensor]:
    """Load the state dict a run saved for one seed.

    Args:
        results_dir: the --output_dir of the training (holds models/, predictions/, results/).
        name: the experiment name the run was tagged with.
        seed: the training seed.

    Returns:
        The tensors of the saved model, on CPU.
    """
    path = os.path.join(results_dir, "models", f"model_{name}", f"seed_{seed}",
                        "pytorch_model.bin")
    if not os.path.isfile(path):
        sys.exit(f"ERROR: no weights at {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def compare_weights(a: Dict[str, torch.Tensor],
                    b: Dict[str, torch.Tensor]) -> Tuple[List[str], float]:
    """Return the names of the tensors that differ and the largest absolute difference."""
    if a.keys() != b.keys():
        sys.exit("ERROR: the two runs saved different tensors, they are not the same model")
    differing: List[str] = []
    worst = 0.0
    for key, left in a.items():
        right = b[key]
        if torch.equal(left, right):
            continue
        differing.append(key)
        delta = (left.float() - right.float()).abs().max().item()
        worst = max(worst, delta)
    return differing, worst


def compare_table(path_a: str, path_b: str) -> Optional[str]:
    """Return a description of the first difference between two CSV files, or None if equal."""
    for path in (path_a, path_b):
        if not os.path.isfile(path):
            return f"missing file {path}"
    left = pd.read_csv(path_a)
    right = pd.read_csv(path_b)
    if left.shape != right.shape:
        return f"different shapes: {left.shape} and {right.shape}"
    if list(left.columns) != list(right.columns):
        return "different columns"
    unequal = (left != right) & ~(left.isna() & right.isna())
    if not unequal.to_numpy().any():
        return None
    row = int(unequal.any(axis=1).to_numpy().argmax())
    columns = ", ".join(left.columns[unequal.iloc[row]])
    return f"first difference at row {row}, column(s) {columns}"


def main() -> None:
    """Compare the two runs and exit non-zero when anything differs."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", help="the --output_dir used by the two runs")
    parser.add_argument("name_a", help="experiment name of the first run")
    parser.add_argument("name_b", help="experiment name of the second run")
    parser.add_argument("--seed", type=int, required=True, help="the seed both runs used")
    args = parser.parse_args()

    print(f"Comparing '{args.name_a}' and '{args.name_b}' at seed {args.seed}", flush=True)

    differing, worst = compare_weights(load_weights(args.results_dir, args.name_a, args.seed),
                                       load_weights(args.results_dir, args.name_b, args.seed))
    if differing:
        print(f"  weights: {len(differing)} tensors differ, largest difference {worst:.3e}")
        print(f"           first ones: {', '.join(differing[:5])}")
    else:
        print("  weights: identical")

    problems = len(differing)
    for kind, template in (("predictions", "predictions/preds_ft_{}_seed{}.csv"),
                           ("metrics", "results/training_metrics_{}_seed{}.csv")):
        difference = compare_table(
            os.path.join(args.results_dir, template.format(args.name_a, args.seed)),
            os.path.join(args.results_dir, template.format(args.name_b, args.seed)))
        if difference is None:
            print(f"  {kind}: identical")
        else:
            print(f"  {kind}: {difference}")
            problems += 1

    if problems:
        sys.exit(f"NOT DETERMINISTIC: {args.name_a} and {args.name_b} differ at seed {args.seed}")
    print(f"DETERMINISTIC: {args.name_a} and {args.name_b} are identical at seed {args.seed}")


if __name__ == "__main__":
    main()
