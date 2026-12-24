#!/usr/bin/env python3

import argparse
import glob
import os
import re
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ppi_metrics import (
    METRIC_ORDER,
    METRIC_LABELS,
    all_metrics,
    load_runs,
    load_prediction_file,
    resolve_dataset,
    align_on_residues,
    fmt_mean_sd,
)


CV_NAME = re.compile(r"^preds_[^_]+_(?P<dataset>.+)_seed[_-]?(?P<seed>\d+)_fold(?P<fold>\d+)\.csv$")


def load_cv_runs(pattern: str,
                 dataset: Optional[str] = None) -> Dict[Tuple[int, int], pd.DataFrame]:
    """
    Returns {(seed, fold): dataframe} for the per-fold prediction files.

    Unlike load_runs, which is keyed on the seed alone and so refuses two files
    of one seed, every (seed, fold) pair here is a run in its own right. All of
    them are pooled into one mean and one SD.
    """
    files = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        raise SystemExit(f"No cross-validation prediction file matches {pattern!r}")

    parsed = []
    for path in files:
        m = CV_NAME.match(os.path.basename(path))
        if not m:
            raise SystemExit(
                f"Cannot read a seed and a fold from the file name: {path}. "
                "Name the files like preds_ft_<dataset>_seed<N>_fold<K>.csv."
            )
        parsed.append((path, m.group("dataset"), int(m.group("seed")), int(m.group("fold"))))

    found = sorted({d for _, d, _, _ in parsed})
    if dataset:
        resolved = resolve_dataset(dataset, found, where=f"in {pattern!r}")
        parsed = [p for p in parsed if p[1] == resolved]
        if not parsed:
            raise SystemExit(
                f"No cross-validation prediction file for dataset {dataset!r} in {pattern!r}."
            )
    elif len(found) > 1:
        raise SystemExit(
            f"{len(found)} training sets found in {pattern!r}: " + ", ".join(found)
            + ".\nPooling runs across training sets would make the mean and the SD "
            "meaningless, so pick one explicitly:\n"
            + "\n".join(f"    ./run_analysis.sh {d}" for d in found)
        )

    runs = {}
    for path, _dataset, seed, fold in parsed:
        if (seed, fold) in runs:
            raise SystemExit(
                f"Two files for seed {seed}, fold {fold}; the second is {path}."
            )
        runs[(seed, fold)] = load_prediction_file(path)

    seeds = sorted({s for s, _ in runs})
    folds = sorted({f for _, f in runs})
    if len(runs) != len(seeds) * len(folds):
        print(f"Warning: {len(runs)} run(s) for {len(seeds)} seed(s) x {len(folds)} fold(s); "
              "the grid is incomplete. Pooling what is there.")
    return runs


def run_columns(key: Any) -> Dict[str, int]:
    """The identifying columns of a run: a seed, and a fold when there is one."""
    if isinstance(key, tuple):
        seed, fold = key
        return {"seed": seed, "fold": fold}
    return {"seed": key}


def main() -> None:
    """Build the seed-variation and cutoff tables as CSV files."""
    parser = argparse.ArgumentParser(description="Seed variation and cutoff tables, as CSV")
    parser.add_argument("--finetuned", required=True,
                        help="Glob of the finetuned prediction files, one per training seed")
    parser.add_argument("--cv_finetuned", default=None,
                        help="Glob of the per-fold prediction files written by cross "
                             "validation (predictions/cv/preds_ft_*_seed*_fold*.csv). "
                             "With it, every fold of every seed is one run and the tables "
                             "pool all of them, instead of using each seed's best fold.")
    parser.add_argument("--frozen", default=None,
                        help="Prediction file of the frozen baseline, if there is one. "
                             "Without it the tables cover the finetuned model alone.")
    parser.add_argument("--dataset", default=None,
                        help="Training set to report, as it appears in the prediction file "
                             "names (preds_ft_<dataset>_seed<N>.csv). Needed only when "
                             "train_jobs.csv produced more than one.")
    parser.add_argument("--out_dir", default="tables")
    parser.add_argument("--main_threshold", type=float, default=0.7,
                        help="Cutoff of the seed-variation table (default 0.7)")
    parser.add_argument("--thresholds", default="0.5,0.6,0.7",
                        help="Cutoffs of the sweep table")
    parser.add_argument("--frozen_name", default="ESM3-PPISites (frozen)")
    parser.add_argument("--ft_name", default="ESM3-PPISites (finetuned)")
    args = parser.parse_args()

    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
    all_thresholds = sorted(set(thresholds) | {args.main_threshold})

    print("Loading predictions")
    # The frozen baseline is trained once, so its file need not carry a seed.
    frozen_runs = (load_runs(args.frozen, "frozen", allow_single=True, dataset=args.dataset)
                   if args.frozen else {})
    pooled_cv = bool(args.cv_finetuned)
    if pooled_cv:
        ft_runs = load_cv_runs(args.cv_finetuned, dataset=args.dataset)
    else:
        ft_runs = load_runs(args.finetuned, "finetuned", dataset=args.dataset)
    frozen_seeds = sorted(frozen_runs)
    ft_seeds = sorted(ft_runs)
    with_frozen = bool(frozen_seeds)
    if pooled_cv:
        seeds = sorted({s for s, _ in ft_seeds})
        folds = sorted({f for _, f in ft_seeds})
        if with_frozen:
            print(f"frozen: {len(frozen_seeds)} run(s); finetuned: {len(ft_seeds)} pooled run(s), "
                  f"{len(seeds)} seed(s) {seeds} x {len(folds)} fold(s) {folds}")
        else:
            print(f"finetuned: {len(ft_seeds)} pooled run(s), "
                  f"{len(seeds)} seed(s) {seeds} x {len(folds)} fold(s) {folds}")
    elif with_frozen:
        print(f"frozen: {len(frozen_seeds)} run(s); finetuned: {len(ft_seeds)} seed(s) {ft_seeds}")
    else:
        print(f"finetuned: {len(ft_seeds)} seed(s) {ft_seeds}")

    named = [(("frozen", s), frozen_runs[s]) for s in frozen_seeds]
    named += [(("ft", s), ft_runs[s]) for s in ft_seeds]
    labels, _groups, probs = align_on_residues(named)

    point = {(threshold, key): all_metrics(labels, probs[key], threshold)
             for threshold in all_thresholds for key in probs}

    def values(threshold: float, tag: str, seeds: list, metric: str) -> list:
        """Return the metric of every run of a model at a cutoff."""
        return [point[(threshold, (tag, s))][metric] for s in seeds]

    models = ([("frozen", args.frozen_name, frozen_seeds)] if with_frozen else []) \
        + [("ft", args.ft_name, ft_seeds)]

    os.makedirs(args.out_dir, exist_ok=True)

    def save(frame: pd.DataFrame, name: str) -> None:
        """Save a table as <name>.csv in the output directory."""
        path = os.path.join(args.out_dir, f"{name}.csv")
        frame.to_csv(path, index=False)
        print(f"Saved {path}")

    # -------------------------------
    # One row per run: the numbers behind the two tables
    # -------------------------------
    per_run = [dict({"model": display, "threshold": threshold},
                    **run_columns(seed), **point[(threshold, (tag, seed))])
               for threshold in all_thresholds
               for tag, display, seeds in models
               for seed in seeds]
    save(pd.DataFrame(per_run), "per_seed_metrics")

    # -------------------------------
    # Seed variation, at the reporting cutoff
    # -------------------------------
    rows = []
    for metric in METRIC_ORDER:
        row = {"Metric": METRIC_LABELS[metric]}
        ft_values = values(args.main_threshold, "ft", ft_seeds, metric)
        if with_frozen:
            frozen_values = values(args.main_threshold, "frozen", frozen_seeds, metric)
            row[args.frozen_name] = fmt_mean_sd(frozen_values)
        row[args.ft_name] = fmt_mean_sd(ft_values)
        if with_frozen:
            row["Delta (FT - frozen)"] = (
                f"{np.nanmean(ft_values) - np.nanmean(frozen_values):.3f}")
        rows.append(row)
    save(pd.DataFrame(rows), "table_seed_variation")

    # -------------------------------
    # The same metrics at each cutoff
    # -------------------------------
    rows = []
    for threshold in thresholds:
        for tag, display, seeds in models:
            row = {"Cutoff": f"{threshold:.1f}", "Model": display}
            for metric in METRIC_ORDER:
                row[METRIC_LABELS[metric]] = fmt_mean_sd(values(threshold, tag, seeds, metric))
            rows.append(row)
        if with_frozen:
            row = {"Cutoff": f"{threshold:.1f}", "Model": "Delta (FT - frozen)"}
            for metric in METRIC_ORDER:
                delta = (np.nanmean(values(threshold, 'ft', ft_seeds, metric))
                         - np.nanmean(values(threshold, 'frozen', frozen_seeds, metric)))
                row[METRIC_LABELS[metric]] = f"{delta:.3f}"
            rows.append(row)
    save(pd.DataFrame(rows), "table_thresholds")

    if pooled_cv:
        seeds_note = (f"mean +/- SD over {len(ft_seeds)} pooled cross-validation runs "
                      f"({len(sorted({s for s, _ in ft_seeds}))} seeds x "
                      f"{len(sorted({f for _, f in ft_seeds}))} folds)")
    else:
        seeds_note = (f"mean +/- SD over {len(ft_seeds)} training seeds"
                      if len(ft_seeds) > 1 else "a single run")
    print(f"\nTables in {os.path.abspath(args.out_dir)}, at cutoff "
          f"{args.main_threshold}, {seeds_note}.")


if __name__ == "__main__":
    main()
