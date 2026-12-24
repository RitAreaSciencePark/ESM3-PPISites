#!/usr/bin/env python3
"""Cross-validation statistics for one seed.

Reads the per_seed_metrics.csv written by seed_tables.py in pooled-CV mode
(one row per seed, fold and cutoff) and reports mean +/- SD across that
seed's folds.

    python cv_seed_stats.py tables/tables_<name>/per_seed_metrics.csv
    python cv_seed_stats.py <file> --seed 43
    python cv_seed_stats.py <file> --threshold 0.5 --out one_seed.csv

With no --seed, the seed whose folds have the highest mean --rank_metric is
used. Note that this is selection on the same numbers you then report, so the
figure is optimistic; it is fine as a description of one seed, not as the
paper's headline result. Prefer passing the seed chosen on validation.
"""

import argparse
import sys

import numpy as np
import pandas as pd

NON_METRIC = {"model", "seed", "fold", "threshold", "run"}


def main() -> None:
    """Print the cross-validation statistics of one seed from per_seed_metrics.csv."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("per_seed_metrics", help="per_seed_metrics.csv from the pooled-CV run")
    parser.add_argument("--seed", type=int, default=None,
                        help="which seed; default is the best on --rank_metric")
    parser.add_argument("--model", default=None,
                        help="restrict to one model, e.g. the finetuned one")
    parser.add_argument("--threshold", type=float, default=None,
                        help="cutoff to report; default is every cutoff present")
    parser.add_argument("--rank_metric", default="f1",
                        help="metric used to pick the seed when --seed is absent")
    parser.add_argument("--digits", type=int, default=3)
    parser.add_argument("--out", default=None, help="also write the table here as CSV")
    args = parser.parse_args()

    frame = pd.read_csv(args.per_seed_metrics)

    for needed in ("seed", "fold"):
        if needed not in frame.columns:
            sys.exit(f"{args.per_seed_metrics} has no '{needed}' column. "
                     "This script expects the per_seed_metrics.csv of a pooled "
                     "cross-validation run, which carries one row per fold.")

    if args.model is not None:
        frame = frame[frame["model"] == args.model]
        if frame.empty:
            sys.exit(f"No rows with model == {args.model!r}")

    if args.threshold is not None and "threshold" in frame.columns:
        at = frame[np.isclose(frame["threshold"], args.threshold)]
        if at.empty:
            have = sorted(frame["threshold"].unique())
            sys.exit(f"No rows at threshold {args.threshold}; present: {have}")
        frame = at

    metrics = [c for c in frame.columns
               if c not in NON_METRIC and pd.api.types.is_numeric_dtype(frame[c])]
    if not metrics:
        sys.exit("No numeric metric columns found.")

    seed = args.seed
    if seed is None:
        if args.rank_metric not in metrics:
            sys.exit(f"--rank_metric {args.rank_metric!r} is not one of: {', '.join(metrics)}")
        means = frame.groupby("seed")[args.rank_metric].mean()
        seed = int(means.idxmax())
        print(f"Seed chosen on mean {args.rank_metric} across folds: {seed} "
              f"({means.max():.{args.digits}f})")
        print("  Chosen on the same numbers reported below, so read it as "
              "descriptive, not as an unbiased estimate.")
    one = frame[frame["seed"] == seed]
    if one.empty:
        sys.exit(f"No rows for seed {seed}; present: {sorted(frame['seed'].unique())}")

    folds = sorted(one["fold"].unique().tolist())
    print(f"Seed {seed}: {len(folds)} fold(s) {folds}")

    group_cols = [c for c in ("model", "threshold") if c in one.columns]
    rows = []
    for keys, chunk in (one.groupby(group_cols) if group_cols else [((), one)]):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["seed"] = seed
        row["n_folds"] = len(chunk)
        for metric in metrics:
            values = chunk[metric].to_numpy(dtype=float)
            mean = np.nanmean(values)
            # Sample SD, matching seed_tables.py. Undefined for a single fold.
            sd = np.nanstd(values, ddof=1) if len(values) > 1 else np.nan
            row[metric] = (f"{mean:.{args.digits}f}" if np.isnan(sd)
                           else f"{mean:.{args.digits}f} \u00b1 {sd:.{args.digits}f}")
        rows.append(row)

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False))

    if args.out:
        table.to_csv(args.out, index=False)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
