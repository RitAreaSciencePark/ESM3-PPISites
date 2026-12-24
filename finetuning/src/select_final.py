#!/usr/bin/env python3
"""
Pick the one model to keep, across training seeds.

There are two levels of selection, and this script is the second:

  within a seed   HuggingFace already does it: load_best_model_at_end=True with
                  metric_for_best_model="eval_f1" keeps the epoch with the best
                  *validation* F1, and train_finetuning.py saves that model to
                  models/model_<dataset>/seed_<seed>/.

  across seeds    this script: reads the per-seed training metrics, takes the
                  best validation score of each seed, and names the winner.

Selection reads validation columns only (`eval_*`). Test columns are shown for
information and never used to choose, so the reported test metrics and the
bootstrap intervals stay honest.

Usage
-----
python src/select_best_seed.py --output_dir results_finetuning
python src/select_best_seed.py --output_dir results_finetuning --metric eval_mcc
"""

import argparse
import glob
import json
import os
import pickle
import re
import shutil
import sys
from typing import Optional, Tuple

import pandas as pd

# Run as `python src/select_best_seed.py ...` from anywhere: put the project
# root on sys.path so `src.*` imports resolve.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ppi_metrics import resolve_dataset


def seed_from_name(path: str) -> int:
    """Return the seed written in a file name (seed<N>)."""
    m = re.search(r"seed[_-]?(\d+)", os.path.basename(path))
    if not m:
        raise ValueError(f"Cannot read a seed from the file name: {path}")
    return int(m.group(1))


def dataset_from_name(path: str) -> Optional[str]:
    """training_metrics_<dataset>_seed<seed>.csv -> <dataset>"""
    base = os.path.basename(path)
    m = re.match(r"training_metrics_(.+)_seed[_-]?\d+\.csv$", base)
    return m.group(1) if m else None


def base_model_of(output_dir: str, dataset: str, seed: int) -> Optional[str]:
    """The base model name from the params pickle train_finetuning.py saved."""
    exact = os.path.join(output_dir, "results", f"params_dict_{dataset}_seed{int(seed)}.pkl")
    candidates = [exact] if os.path.exists(exact) else sorted(
        glob.glob(os.path.join(output_dir, "results", "params_dict_*.pkl")))
    for path in candidates:
        try:
            with open(path, "rb") as handle:
                saved = pickle.load(handle)
            if saved.get("model_name"):
                return saved["model_name"]
        except Exception:  # noqa: BLE001
            continue
    return None


WEIGHT_FILES = ("pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json",
                "model.safetensors.index.json")


def has_weights(directory: str) -> bool:
    """True when the directory itself holds the weights, not only checkpoints."""
    return any(os.path.exists(os.path.join(directory, name)) for name in WEIGHT_FILES)


def newest_checkpoint(directory: str) -> Optional[str]:
    """The checkpoint-<step> subdirectory with the highest step, if any."""
    found = []
    for name in os.listdir(directory):
        m = re.fullmatch(r"checkpoint-(\d+)", name)
        if m and os.path.isdir(os.path.join(directory, name)):
            found.append((int(m.group(1)), os.path.join(directory, name)))
    return max(found)[1] if found else None


def resolve_source(checkpoint: str) -> Tuple[str, bool]:
    """
    What to copy, and what to leave behind.

    train_finetuning.py points the Trainer at models/model_<dataset>/seed_<N>,
    so that directory holds the final weights at its top level AND every
    intermediate checkpoint-<step> subdirectory. Only the top level is the
    model that was loaded at the end of training (load_best_model_at_end), so
    the checkpoints are left out and the copy stays small.
    """
    if has_weights(checkpoint):
        return checkpoint, True
    newest = newest_checkpoint(checkpoint)
    if newest:
        print(f"No weights at the top level of {checkpoint}; "
              f"using {os.path.basename(newest)}")
        return newest, False
    return checkpoint, False


def save_final_model(final_path: str, winner: dict, args: argparse.Namespace, dataset: str,
                     summary_path: str) -> None:
    """Copy (or symlink) the winning checkpoint to `final_path`, with a record."""
    source, skip_checkpoints = resolve_source(os.path.abspath(winner["checkpoint"]))
    if os.path.lexists(final_path):
        if not args.force:
            print(f"{final_path} already exists; left alone. Pass --force to replace it.")
            return
        if os.path.islink(final_path) or os.path.isfile(final_path):
            os.unlink(final_path)
        else:
            shutil.rmtree(final_path)

    os.makedirs(os.path.dirname(os.path.abspath(final_path)), exist_ok=True)
    if args.final_symlink:
        os.symlink(source, final_path)
        print(f"{final_path} -> {source}")
    else:
        # The intermediate checkpoints are training state, not the model.
        ignore = shutil.ignore_patterns("checkpoint-*") if skip_checkpoints else None
        shutil.copytree(source, final_path, ignore=ignore)
        size = sum(os.path.getsize(os.path.join(root, name))
                   for root, _dirs, names in os.walk(final_path) for name in names)
        print(f"Copied {source} -> {final_path} ({size / 1e6:.1f} MB"
              + (", without the checkpoint-* directories)" if skip_checkpoints else ")"))

    record = {
        "selected_seed": int(winner["seed"]),
        "selected_on": args.metric,
        "selected_on_split": "validation",
        "best_score": float(winner[args.metric]),
        "dataset": dataset or "",
        "source_checkpoint": source,
        "selection_source": os.path.abspath(summary_path),
        # The base model the run fine-tuned, so the saved directory can be used
        # on another machine without the training run beside it.
        "base_model": base_model_of(args.output_dir, dataset, winner["seed"]),
        "command": " ".join(sys.argv),
    }
    record_path = os.path.join(final_path, "selection.json") if os.path.isdir(final_path) \
        else f"{final_path}_selection.json"
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2, default=str)
    print(f"Selection recorded in {record_path}")


def link_stable_name(models_dir: str, final_path: str) -> None:
    """
    models/final_model, pointing at the directory just written.

    run_final_model.py loads <output_dir>/models/final_model by default, so the
    saved model can carry a self-describing name and still be found with no
    arguments.
    """
    link = os.path.join(models_dir, "final_model")
    if os.path.abspath(link) == os.path.abspath(final_path):
        return
    if os.path.lexists(link):
        if not os.path.islink(link):
            print(f"{link} exists and is not a symlink; leaving it alone. "
                  f"Point run_final_model.py at {final_path} with --model_dir.")
            return
        os.unlink(link)
    os.symlink(os.path.abspath(final_path), link)
    print(f"{link} -> {final_path}")


def main() -> None:
    """Rank the seeds on validation, record the winner and save it as the final model."""
    parser = argparse.ArgumentParser(description="Select the best seed by validation score")
    parser.add_argument("--output_dir", default="results_finetuning",
                        help="The --output_dir given to train_finetuning.py")
    parser.add_argument("--dataset", default=None,
                        help="Training set to select within, as it appears in the metrics "
                             "file names (training_metrics_<dataset>_seed<N>.csv). Needed "
                             "only when train_jobs.csv produced more than one.")
    parser.add_argument("--metric", default="eval_auprc",
                        help="Validation column to select on; must start with 'eval_' "
                             "(default eval_auprc, which is averaged over all cutoffs; "
                             "eval_f1, eval_mcc, ... also work)")
    parser.add_argument("--greater_is_better", action="store_true", default=True)
    parser.add_argument("--out", default=None,
                        help="Where the summary JSON goes (default <output_dir>/best_model.json)")
    parser.add_argument("--link", default=None,
                        help="Symlink pointing at the winning checkpoint "
                             "(default <output_dir>/models/best_model)")
    parser.add_argument("--final_model", default=None,
                        help="Full path the winning checkpoint is saved to, overriding "
                             "--final_name")
    parser.add_argument("--final_name", default=None,
                        help="Name of the saved model directory under <output_dir>/models "
                             "(default final_model_<dataset>_seed<N>). A final_model "
                             "symlink is pointed at it either way, which is what "
                             "run_final_model.py loads.")
    parser.add_argument("--no_final_model", action="store_true",
                        help="Only rank the seeds; do not save final_model")
    parser.add_argument("--final_symlink", action="store_true",
                        help="Symlink final_model at the winner instead of copying it")
    parser.add_argument("--force", action="store_true",
                        help="Replace an existing final_model")
    args = parser.parse_args()

    if not args.metric.startswith("eval_"):
        raise SystemExit(
            f"--metric must be a validation column (eval_*), got {args.metric!r}. "
            "Selecting on a test_* column would bias the reported metrics and the "
            "bootstrap intervals."
        )

    results_dir = os.path.join(args.output_dir, "results")
    models_dir = os.path.join(args.output_dir, "models")
    predictions_dir = os.path.join(args.output_dir, "predictions")

    pattern = os.path.join(results_dir, "training_metrics_*_seed*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No per-seed metrics file matches {pattern}")

    # train_jobs.csv may hold several training sets. Selecting a "best seed"
    # across different training sets would be meaningless, so refuse to pool.
    datasets = sorted({d for d in map(dataset_from_name, files) if d})
    resolved_dataset = None
    if args.dataset:
        resolved_dataset = resolve_dataset(args.dataset, datasets, where=f"in {results_dir}")
        files = [f for f in files if dataset_from_name(f) == resolved_dataset]
    elif len(datasets) == 1:
        resolved_dataset = datasets[0]
    elif len(datasets) > 1:
        raise SystemExit(
            f"{len(datasets)} training sets found in {results_dir}: " + ", ".join(datasets)
            + ".\nSeeds of different training sets are not comparable, so pick one:\n"
            + "\n".join(f"    ./run_analysis.sh {d}" for d in datasets)
        )

    rows = []
    for path in files:
        seed = seed_from_name(path)
        dataset = dataset_from_name(path)
        df = pd.read_csv(path)
        if args.metric not in df.columns:
            raise SystemExit(f"{path} has no column {args.metric!r}. "
                             f"Available: {sorted(c for c in df.columns if c.startswith('eval_'))}")
        series = pd.to_numeric(df[args.metric], errors="coerce")
        if series.notna().sum() == 0:
            print(f"Warning: {os.path.basename(path)} has no value for {args.metric}; skipped.")
            continue
        best_idx = series.idxmax() if args.greater_is_better else series.idxmin()
        best = df.loc[best_idx]

        checkpoint = (os.path.join(models_dir, f"model_{dataset}", f"seed_{seed}")
                      if dataset else None)
        preds = (os.path.join(predictions_dir, f"preds_ft_{dataset}_seed{seed}.csv")
                 if dataset else None)

        row = {
            "seed": seed,
            "dataset": dataset,
            "epoch": best.get("epoch"),
            args.metric: float(series.loc[best_idx]),
            "checkpoint": checkpoint,
            "checkpoint_exists": bool(checkpoint and os.path.isdir(checkpoint)),
            "predictions": preds,
            "predictions_exist": bool(preds and os.path.isfile(preds)),
            "metrics_file": path,
        }
        # Informative only: never used to select.
        for extra in ("eval_mcc", "eval_f1", "test_f1", "test_mcc"):
            if extra in df.columns and extra != args.metric:
                value = pd.to_numeric(df[extra], errors="coerce").loc[best_idx]
                row[extra] = float(value) if pd.notna(value) else None
        rows.append(row)

    if not rows:
        raise SystemExit("No usable per-seed metrics found.")

    table = pd.DataFrame(rows).sort_values(args.metric, ascending=not args.greater_is_better)
    show_cols = [c for c in ["seed", "epoch", args.metric, "eval_mcc", "test_f1", "test_mcc",
                             "checkpoint_exists", "predictions_exist"] if c in table.columns]
    print(f"\nPer-seed selection on {args.metric} (validation):")
    print(table[show_cols].to_string(index=False))

    winner = table.iloc[0]
    print(f"\nBest seed: {int(winner['seed'])}  "
          f"({args.metric} = {winner[args.metric]:.4f} at epoch {winner['epoch']})")
    print(f"   Checkpoint:  {winner['checkpoint']}"
          f"{'' if winner['checkpoint_exists'] else '   not on disk'}")
    print(f"   Predictions: {winner['predictions']}"
          f"{'' if winner['predictions_exist'] else '   not on disk'}")
    if not winner["checkpoint_exists"]:
        print("   (was train_finetuning.py run with --no_save_model?)")

    # -------------------------------
    # Write the summary and point a stable name at the winner
    # -------------------------------
    # Per dataset, so two training sets do not overwrite each other.
    tag = f"_{resolved_dataset}" if resolved_dataset else ""
    out_path = args.out or os.path.join(args.output_dir, f"best_model{tag}.json")
    summary = {
        "selected_on": args.metric,
        "selected_on_split": "validation",
        "best_seed": int(winner["seed"]),
        "best_epoch": None if pd.isna(winner["epoch"]) else float(winner["epoch"]),
        "best_score": float(winner[args.metric]),
        "checkpoint": winner["checkpoint"],
        "predictions": winner["predictions"],
        "per_seed": table.to_dict(orient="records"),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSummary written to {out_path}")

    table.to_csv(os.path.join(results_dir, f"seed_selection{tag}_{args.metric}.csv"),
                 index=False)

    link_path = args.link or os.path.join(models_dir, f"best_model{tag}")
    if winner["checkpoint_exists"]:
        target = os.path.abspath(winner["checkpoint"])
        try:
            if os.path.islink(link_path) or os.path.exists(link_path):
                if os.path.islink(link_path):
                    os.unlink(link_path)
                else:
                    print(f"{link_path} exists and is not a symlink; leaving it alone.")
                    link_path = None
            if link_path:
                os.symlink(target, link_path)
                print(f"{link_path} -> {target}")
        except OSError as exc:  # noqa: BLE001
            print(f"Could not create the symlink ({exc}). The checkpoint is at {target}")

    # -------------------------------
    # The winner, under the name the rest of the pipeline loads
    # -------------------------------
    # run_final_model.py defaults to <output_dir>/models/final_model, so saving
    # it here is what turns "seed N won" into weights on disk. Nothing is
    # recomputed: the checkpoint is copied as it is.
    if not args.no_final_model and winner["checkpoint_exists"]:
        # A self-describing directory name, with models/final_model pointing at
        # it so run_final_model.py still finds it with no arguments.
        default_name = args.final_name or f"final_model{tag}_seed{int(winner['seed'])}"
        final_path = args.final_model or os.path.join(models_dir, default_name)
        save_final_model(final_path, winner, args, resolved_dataset, out_path)
        if os.path.lexists(final_path):
            link_stable_name(models_dir, final_path)

    # Machine-readable last lines, read by run_analysis.sh.
    if resolved_dataset:
        print(f"RESOLVED_DATASET={resolved_dataset}")
    print(f"BEST_SEED={int(winner['seed'])}")


if __name__ == "__main__":
    main()
