#!/usr/bin/env python3
import argparse
import glob
import os
import pickle
import random
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# cuBLAS reductions are reproducible only with a fixed workspace, chosen before CUDA starts
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # enforcing determinism

import torch

from transformers import AutoTokenizer, T5Tokenizer
from transformers import TrainingArguments, Trainer, TrainerCallback, EarlyStoppingCallback
from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

from sklearn.metrics import (accuracy_score, average_precision_score, precision_score,
                             recall_score, roc_auc_score)

from src.models import ModelForResidueClassification
from src.data_utils import load_biodl_dataset
from src.dataset_class import ResidueInterfaceDataset
import src.evaluation
from src.evaluation import compute_metrics

from src.prediction_io import save_residue_predictions, protein_ids_from_sequences, read_id_column

DECISION_THRESHOLD = src.evaluation.DECISION_THRESHOLD


def set_seed(seed: int = 42) -> None:
    """
    Sets the seed for reproducibility across Python, NumPy, PyTorch, and Hugging Face.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU
    torch.backends.cudnn.deterministic = True   # enforcing determinism
    torch.backends.cudnn.benchmark = False      # enforcing determinism
    # The cuDNN attention backend of scaled_dot_product_attention has a
    # non-deterministic backward pass; without it torch falls back to the
    # flash/math kernels, whose deterministic paths are used below.
    torch.backends.cuda.enable_cudnn_sdp(False)         # enforcing determinism
    torch.use_deterministic_algorithms(True, warn_only=False)   # enforcing determinism

    print(f"Seed set to {seed} for all random number generators.", flush=True)


# -------------------------------
# Wrapper to guarantee Precision & Recall
# -------------------------------
def enhanced_compute_metrics(eval_pred: Any) -> Dict[str, float]:
    """Return the metrics of compute_metrics plus precision, recall, ROC AUC and AUPRC."""
    metrics = compute_metrics(eval_pred)

    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]

    probs = 1 / (1 + np.exp(-logits))
    preds = (probs > DECISION_THRESHOLD).astype(int)

    labels_flat = labels.flatten()
    preds_flat = preds.flatten()
    probs_flat = probs.flatten()

    mask = labels_flat != -100
    labels_masked = labels_flat[mask]
    preds_masked = preds_flat[mask]
    probs_masked = probs_flat[mask]

    if not any("precision" in k.lower() for k in metrics):
        metrics["precision"] = precision_score(labels_masked, preds_masked, average='binary',
                                               zero_division=0)
        metrics["recall"] = recall_score(labels_masked, preds_masked, average='binary',
                                         zero_division=0)

    if not any("accuracy" in k.lower() for k in metrics):
        metrics["accuracy"] = accuracy_score(labels_masked, preds_masked)

    if not any("roc_auc" in k.lower() for k in metrics):
        try:
            metrics["roc_auc"] = roc_auc_score(labels_masked, probs_masked)
        except ValueError:
            metrics["roc_auc"] = float('nan')

    if not any("auprc" in k.lower() for k in metrics):
        try:
            metrics["auprc"] = average_precision_score(labels_masked, probs_masked)
        except ValueError:
            metrics["auprc"] = float('nan')

    return metrics


# -------------------------------
# Custom Trainer for Train Set Evaluation
# -------------------------------
class CustomTrainer(Trainer):
    """Trainer that also evaluates the train and test sets at every evaluation."""

    def __init__(self, *args: Any, test_dataset: Any = None, **kwargs: Any) -> None:
        """Keep the test set next to the usual Trainer arguments."""
        super().__init__(*args, **kwargs)
        self.test_dataset = test_dataset

    def evaluate(self, eval_dataset: Any = None, ignore_keys: Any = None,
                 metric_key_prefix: str = "eval") -> Dict[str, float]:
        """Evaluate the validation set and, with it, the train and test sets."""
        eval_results = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)

        if metric_key_prefix == "eval":
            if self.train_dataset is not None:
                super().evaluate(self.train_dataset, ignore_keys, "train")
            if self.test_dataset is not None:
                super().evaluate(self.test_dataset, ignore_keys, "test")

        return eval_results
# -------------------------------
# Custom Callback for CSV Logging
# -------------------------------


class CSVLoggerCallback(TrainerCallback):
    """
    A Custom Callback that groups log history by epoch and shapes it
    into the specified structure continuously during training.
    """
    def __init__(self, file_path: str) -> None:
        """Remember the CSV the training log is written to."""
        self.file_path = file_path

        self.expected_cols = [
            "epoch", "is_best", "train_step_loss", "train_loss", "train_mcc", "train_f1",
            "train_accuracy", "train_precision", "train_recall", "train_roc_auc", "train_auprc",
            "eval_loss", "eval_mcc", "eval_f1", "eval_accuracy", "eval_precision",
            "eval_recall", "eval_roc_auc", "eval_auprc", "test_loss", "test_mcc", "test_f1",
            "test_accuracy", "test_precision", "test_recall", "test_roc_auc", "test_auprc"]

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: Any = None,
                    **kwargs: Any) -> None:
        """Rewrite the training log CSV, one row per epoch, after every evaluation."""
        if not state.log_history:
            return

        df_data = {}
        # Group logs by epoch
        for log in state.log_history:
            epoch = log.get("epoch")
            if epoch is None:
                continue

            epoch_int = round(epoch)  # map to nearest integer epoch

            # FIX: Initialize the dictionary for this epoch unconditionally
            if epoch_int not in df_data:
                df_data[epoch_int] = {"epoch": epoch_int}

            for k, v in log.items():
                if k == "loss":
                    # FIX: Use epoch_int consistently
                    df_data[epoch_int]["train_step_loss"] = v
                elif k != "epoch" and not k.startswith("test_"):
                    # FIX: Use epoch_int consistently
                    df_data[epoch_int][k] = v

        df = pd.DataFrame(list(df_data.values()))

        # Calculate the current best epoch based on eval_loss
        df["is_best"] = False
        if "eval_f1" in df.columns:
            best_idx = df["eval_f1"].idxmax()
            if pd.notna(best_idx):
                df.loc[best_idx, "is_best"] = True

        # Ensure all expected columns exist
        for col in self.expected_cols:
            if col not in df.columns:
                df[col] = None

        # Filter out extra Hugging Face default columns and sort
        df = df[[c for c in self.expected_cols if c in df.columns]]
        df.to_csv(self.file_path, index=False)


# -------------------------------
# One training run (a single seed)
# -------------------------------
def run_seed(args: argparse.Namespace, seed: int, datasets: Tuple[Any, Any, Any],
             pos_weight_val: Any, tokenizer: Any, test_protein_ids: Sequence[str],
             test_sequences: Sequence[str], dataset_name: str, model_output_root: str,
             results_output_dir: str, predictions_dir: str,
             run_tag: str = "") -> Tuple[Dict[str, float], str, Dict[str, Any]]:
    """Train one seed on the train set, evaluate it on the test set and save its outputs."""

    train_dataset, val_dataset, test_dataset = datasets

    set_seed(seed)

    # Each seed gets its own checkpoint directory, so runs do not overwrite each other.
    model_output_dir = os.path.join(model_output_root, f"seed_{seed}{run_tag}")
    os.makedirs(model_output_dir, exist_ok=True)

    # -------------------------------
    # Model
    # -------------------------------
    model = ModelForResidueClassification(model_name=args.model_name,
                                          pos_weight=pos_weight_val, num_unfrozen_layers=None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # -------------------------------
    # Training arguments
    # -------------------------------
    training_args_dict = {
        "output_dir": model_output_dir,  # Checkpoints directly to new model dir
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_batch,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_safetensors": False,
        "logging_dir": "./logs",
        "logging_steps": 10,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_f1",
        "greater_is_better": True,
        "save_total_limit": 3,
        "fp16": True,
        "report_to": "none",
        "weight_decay": args.weight_decay,
        "learning_rate": args.lr,
        "seed": seed,
        "data_seed": seed,
        "dataloader_num_workers": args.dataloader_workers,
    }

    training_args = TrainingArguments(**training_args_dict)

    metrics_csv_path = os.path.join(results_output_dir,
                                    f"training_metrics_{dataset_name}_seed{seed}{run_tag}.csv")
    csv_callback = CSVLoggerCallback(metrics_csv_path)

    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=15,
        early_stopping_threshold=0.001
    )

    # -------------------------------
    # Trainer
    # -------------------------------
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        test_dataset=test_dataset,
        compute_metrics=enhanced_compute_metrics,
        callbacks=[csv_callback, early_stopping]
    )

    trainer.train()

    print(f"[seed {seed}] Best checkpoint (by {training_args.metric_for_best_model}): "
          f"{trainer.state.best_model_checkpoint}", flush=True)
    print(f"[seed {seed}] Best metric value: {trainer.state.best_metric}", flush=True)

    print(f"[seed {seed}] Evaluating on test set...", flush=True)
    # metric_key_prefix="test" makes compute_metrics output "test_mcc", "test_precision", ...
    test_metrics = trainer.evaluate(test_dataset, metric_key_prefix="test")
    print(f"[seed {seed}] Test metrics:", test_metrics, flush=True)

    # -------------------------------
    prediction_output = trainer.predict(test_dataset, metric_key_prefix="test")
    pred_logits = prediction_output.predictions
    if isinstance(pred_logits, tuple):
        pred_logits = pred_logits[0]
    preds_path = os.path.join(
        predictions_dir, f"preds_ft_{dataset_name}_seed{seed}{run_tag}.csv"
    )
    save_residue_predictions(pred_logits, prediction_output.label_ids, test_protein_ids,
                             preds_path, sequences=test_sequences,
                             threshold=args.prediction_threshold)

    # -------------------------------
    if args.save_model:
        trainer.save_model(model_output_dir)
        tokenizer.save_pretrained(model_output_dir)
        print(f"[seed {seed}] Model and Tokenizer saved to {model_output_dir}", flush=True)

    # -------------------------------
    # Finalize and Save Performance Metrics
    # -------------------------------
    metrics = trainer.state.log_history
    df_data = {}
    for log in metrics:
        epoch = log.get("epoch")
        if epoch is None:
            continue
        epoch = round(epoch, 4)
        if epoch not in df_data:
            df_data[epoch] = {"epoch": epoch}

        for k, v in log.items():
            if k == "loss":
                df_data[epoch]["train_step_loss"] = v
            elif k != "epoch":  # and not k.startswith("test_"):
                df_data[epoch][k] = v

    metrics_df = pd.DataFrame(list(df_data.values()))
    metrics_df["is_best"] = False

    if "eval_f1" in metrics_df.columns:
        best_idx = metrics_df["eval_f1"].idxmax()
        if pd.notna(best_idx):
            metrics_df.loc[best_idx, "is_best"] = True

            # Since load_best_model_at_end=True, the test metrics come from the best model.
            # "epoch" is left out on purpose: it belongs to the final evaluation, and
            # writing it here relabelled the best row with the last epoch of the run.
            for k, v in test_metrics.items():
                if k in csv_callback.expected_cols and k != "epoch":
                    metrics_df.loc[best_idx, k] = v

    # Add any missing required columns and enforce strict order
    for col in csv_callback.expected_cols:
        if col not in metrics_df.columns:
            metrics_df[col] = None

    metrics_df = metrics_df[csv_callback.expected_cols]
    metrics_df.to_csv(metrics_csv_path, index=False)

    dict_to_save = {
        "seed": seed,
        "model_name": args.model_name,
        "training_args": training_args_dict,
        "training_metrics": metrics_df,
        "test_metrics": test_metrics,
        "predictions_file": preds_path,
        "train_file": args.train_file,
        "test_file": args.test_file,
        "val_file": args.val_file
    }

    # Save details parameters in the performances folder
    params_path = os.path.join(results_output_dir,
                               f"params_dict_{dataset_name}_seed{seed}{run_tag}.pkl")
    with open(params_path, "wb") as f:
        pickle.dump(dict_to_save, f)

    print(f"[seed {seed}] Performances and Metrics saved to results folder", flush=True)

    # Free the GPU before the next seed starts.
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_row = {}
    best_rows = metrics_df[metrics_df["is_best"] == True]      # noqa: E712
    if len(best_rows):
        best_row = best_rows.iloc[-1].to_dict()
    artefacts = {
        "metrics_csv": metrics_csv_path,
        "params": params_path,
        "model_dir": model_output_dir,
        "predictions": preds_path,
        "best_row": best_row,
    }

    return test_metrics, preds_path, artefacts


def collect_seed_metrics(results_output_dir: str, dataset_name: str) -> pd.DataFrame:
    """Pool the per-seed test metric files of one dataset into a single table.

    Args:
        results_output_dir: folder holding test_metrics_per_seed_ft_<dataset>_seed<N>.csv.
        dataset_name: experiment name used in those file names.

    Returns:
        One row per seed, sorted by seed; the newest file wins if a seed was rerun.
    """
    pattern = os.path.join(results_output_dir,
                           f"test_metrics_per_seed_ft_{dataset_name}_seed*.csv")
    frames = [pd.read_csv(path) for path in sorted(glob.glob(pattern))]
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames, ignore_index=True)
    return table.drop_duplicates(subset="seed", keep="last").sort_values("seed")


CV_SELECT_METRIC = "eval_f1"


def fold_indices(n_items: int, n_folds: int, seed: int) -> List[np.ndarray]:
    """
    The validation indices of each fold: the proteins shuffled with `seed` and
    cut into `n_folds` blocks. The seed decides the partition, so every
    training seed sees a different split, which is what makes the spread across
    seeds meaningful.
    """
    order = np.random.default_rng(seed).permutation(n_items)
    return [np.sort(block) for block in np.array_split(order, n_folds)]


def subset(sequences: Sequence, labels: Sequence, indices: Sequence[int]) -> Tuple[list, list]:
    """Return the sequences and labels at the given indices."""
    return [sequences[i] for i in indices], [labels[i] for i in indices]


def run_cross_validation(args: argparse.Namespace, seed: int, train_seqs: Sequence[str],
                         train_labels: Sequence, test_dataset: Any, tokenizer: Any,
                         test_protein_ids: Sequence[str], test_seqs: Sequence[str],
                         dataset_name: str, model_output_root: str, results_output_dir: str,
                         predictions_dir: str) -> Tuple[Dict[str, float], Optional[str]]:
    """Run the k folds of one seed and return the test metrics and predictions of its best fold."""

    cv_results = os.path.join(results_output_dir, "cv")
    cv_predictions = os.path.join(predictions_dir, "cv")
    os.makedirs(cv_results, exist_ok=True)
    os.makedirs(cv_predictions, exist_ok=True)

    blocks = fold_indices(len(train_seqs), args.folds, seed)
    wanted = range(1, args.folds + 1) if args.fold is None else [args.fold]
    if args.fold is not None and not 1 <= args.fold <= args.folds:
        raise SystemExit(f"--fold must be between 1 and {args.folds}, got {args.fold}")

    rows, runs = [], {}
    for k in wanted:
        validation_idx = blocks[k - 1]
        training_idx = np.setdiff1d(np.arange(len(train_seqs)), validation_idx)
        fold_train_seqs, fold_train_labels = subset(train_seqs, train_labels, training_idx)
        fold_val_seqs, fold_val_labels = subset(train_seqs, train_labels, validation_idx)

        print(f"\n{'-'*70}\nSeed {seed}, fold {k}/{args.folds}: "
              f"{len(fold_train_seqs)} train, {len(fold_val_seqs)} validation proteins"
              f"\n{'-'*70}", flush=True)

        # The class imbalance is that of this fold's training part.
        flat = np.concatenate(fold_train_labels)
        positives = (flat == 1).sum()
        negatives = (flat == 0).sum()
        pos_weight_val = [float(negatives / (positives + 1e-6))]

        datasets = (
            ResidueInterfaceDataset(fold_train_seqs, fold_train_labels, tokenizer),
            ResidueInterfaceDataset(fold_val_seqs, fold_val_labels, tokenizer),
            test_dataset,
        )
        test_metrics, _preds, artefacts = run_seed(
            args, seed, datasets, pos_weight_val, tokenizer, test_protein_ids, test_seqs,
            dataset_name, model_output_root, cv_results, cv_predictions,
            run_tag=f"_fold{k}",
        )
        runs[k] = (test_metrics, artefacts)
        row = {"seed": seed, "fold": k,
               "n_train": len(fold_train_seqs), "n_val": len(fold_val_seqs)}
        row.update({key: value for key, value in artefacts["best_row"].items()
                    if key.startswith("eval_") and isinstance(value, (int, float))})
        row.update({key: value for key, value in test_metrics.items()
                    if isinstance(value, (int, float))})
        rows.append(row)

    cv_table = pd.DataFrame(rows)
    cv_path = os.path.join(cv_results, f"cv_metrics_{dataset_name}_seed{seed}.csv")
    cv_table.to_csv(cv_path, index=False)
    print(f"\nCross-validation over {len(rows)} fold(s) written to {cv_path}", flush=True)
    numeric = [c for c in cv_table.columns if c.startswith(("eval_", "test_"))]
    if numeric and len(cv_table) > 1:
        print(cv_table[numeric].agg(["mean", "std"]).to_string(), flush=True)

    def fold_score(k: int) -> float:
        """Return the validation score of fold k (minus infinity when it has none)."""
        row = runs[k][1]["best_row"]
        for column in (CV_SELECT_METRIC, "eval_f1"):
            value = row.get(column)
            if isinstance(value, (int, float)) and pd.notna(value):
                return float(value)
        return float("-inf")

    best_fold = max(runs, key=fold_score)
    print(f"Seed {seed}: fold {best_fold} has the best validation score "
          f"({fold_score(best_fold):.4f}); its model is the seed's model.", flush=True)

    if args.fold is not None and len(runs) < args.folds:
        print("Only one fold was run, so the per-seed files are that fold's. "
              "Run every fold for the cross-validation estimate.", flush=True)

    chosen = runs[best_fold][1]
    canonical = {
        chosen["metrics_csv"]: os.path.join(
            results_output_dir, f"training_metrics_{dataset_name}_seed{seed}.csv"),
        chosen["params"]: os.path.join(
            results_output_dir, f"params_dict_{dataset_name}_seed{seed}.pkl"),
        chosen["predictions"]: os.path.join(
            predictions_dir, f"preds_ft_{dataset_name}_seed{seed}.csv"),
    }
    for source, target in canonical.items():
        if os.path.exists(source):
            shutil.copyfile(source, target)
            print(f"  {os.path.basename(source)} -> {os.path.basename(target)}", flush=True)

    link = os.path.join(model_output_root, f"seed_{seed}")
    target = os.path.abspath(chosen["model_dir"])
    if os.path.isdir(target):
        if os.path.islink(link):
            os.unlink(link)
        elif os.path.exists(link):
            print(f"  {link} exists and is not a symlink; leaving it alone.", flush=True)
            link = None
        if link:
            os.symlink(target, link)
            print(f"  {link} -> {target}", flush=True)

    return runs[best_fold][0], canonical.get(chosen["predictions"])


# -------------------------------
# Main
# -------------------------------
def main() -> None:
    """Parse the arguments and train every requested seed."""
    global DECISION_THRESHOLD

    # -------------------------------
    # Argument parser
    # -------------------------------
    parser = argparse.ArgumentParser(
        description="Fine-tune ESM3, ESM2 or Ankh on residue classification")

    parser.add_argument("--model_name", type=str, default="EvolutionaryScale/esm3-sm-open-v1",
                        help="Model name or path")
    parser.add_argument("--train_file", type=str, required=True, help="Path to training CSV file")
    parser.add_argument("--val_file", type=str, default="",
                        help="Path to validation CSV file. Leave it empty (an empty cell "
                             "in train_jobs.csv) to run --folds-fold cross validation on "
                             "the training file instead, once per seed.")
    parser.add_argument("--folds", type=int, default=5,
                        help="Number of cross-validation folds used when --val_file is "
                             "empty (default 5)")
    parser.add_argument("--fold", type=int, default=None,
                        help="Run only this fold (1-based), for one SLURM task per fold")
    parser.add_argument("--test_file", type=str, required=True, help="Path to testing CSV file")
    parser.add_argument("--dataset_type", type=str, default="p", help="Dataset type (e.g., 'p')")
    parser.add_argument("--output_dir", type=str, default="./finetuning", help="Output directory")
    parser.add_argument("--num_train_epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--gradient_batch", type=int, default=2,
                        help="number of mini-batches for gradient accumulation ")
    parser.add_argument("--weight_decay", type=float, default=0.05,
                        help="L2 regularization strength")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--dataloader_workers", type=int, default=4,
                        help="Processes that tokenize the batches while the GPU trains "
                             "(0 = in the training process, as before).")
    # --- robustness across training seeds -------------------------------
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46",
                        help="Comma-separated training seeds, one independent run each. "
                             "Pass a single seed (e.g. '--seeds 43') to run one seed per "
                             "SLURM job instead of looping inside one job.")
    parser.add_argument("--prediction_threshold", type=float, default=0.7,
                        help="Cutoff behind the 0/1 prediction column of the saved "
                             "per-residue predictions (default 0.7). Independent of "
                             "--decision_threshold, which only affects the metrics "
                             "printed while training")
    parser.add_argument("--decision_threshold", type=float, default=0.6,
                        help="Probability cutoff used for the metrics logged during training")
    parser.add_argument("--id_column", type=str, default=None,
                        help="Column of the test CSV holding the protein ids. Left out, "
                             "the usual names are tried (uniprot_id first); the run stops "
                             "if none is found, rather than inventing identifiers.")
    parser.add_argument("--no_save_model", dest="save_model", action="store_false",
                        help="Do not save the best model of every seed (they are saved by default: "
                             "the bootstrap is run later between two saved models)")
    parser.add_argument("--experiment_name", default="")

    parser.set_defaults(save_model=True)

    args = parser.parse_args()

    DECISION_THRESHOLD = args.decision_threshold
    src.evaluation.DECISION_THRESHOLD = args.decision_threshold
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    print(f"Running {len(seeds)} seed(s): {seeds}", flush=True)

    # -------------------------------
    train_file_name = os.path.basename(args.train_file)
    # dataset_name = train_file_name.rsplit('.', 1)[0]
    dataset_name = args.experiment_name or train_file_name.rsplit('.', 1)[0]

    model_output_root = os.path.join(args.output_dir, "models", f"model_{dataset_name}")
    results_output_dir = os.path.join(args.output_dir, "results")
    predictions_dir = os.path.join(args.output_dir, "predictions")

    os.makedirs(model_output_root, exist_ok=True)
    os.makedirs(results_output_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)

    # -------------------------------
    # Load sequences and labels
    # -------------------------------
    train_seqs, train_labels = load_biodl_dataset(args.train_file, dataset_type=args.dataset_type)
    test_seqs, test_labels = load_biodl_dataset(args.test_file, dataset_type=args.dataset_type)

    cross_validate = not str(args.val_file).strip()
    if cross_validate:
        val_seqs, val_labels = [], []
        print(f"No validation file: {args.folds}-fold cross validation on "
              f"{args.train_file}, once per seed.", flush=True)
    else:
        val_seqs, val_labels = load_biodl_dataset(args.val_file, dataset_type=args.dataset_type)

    print(f"Training samples: {len(train_seqs)}", flush=True)
    print("Validation samples: "
          + ("from the folds" if cross_validate else str(len(val_seqs))), flush=True)
    print(f"Test samples: {len(test_seqs)}", flush=True)

    test_protein_ids = protein_ids_from_sequences(
        test_seqs, read_id_column(args.test_file, args.id_column, len(test_seqs))
    )
    print(f"Protein ids: {test_protein_ids[0]} ... ({len(test_protein_ids)} proteins)",
          flush=True)

    # -------------------------------
    # Tokenizer & Datasets
    # -------------------------------
    if any(x in args.model_name for x in ["ankh", "T5", "t5"]):
        tokenizer = T5Tokenizer.from_pretrained(args.model_name, do_lower_case=False, legacy=True)
    elif "esm3" in args.model_name:
        tokenizer = EsmSequenceTokenizer()
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_dataset = ResidueInterfaceDataset(train_seqs, train_labels, tokenizer)
    val_dataset = (None if cross_validate
                   else ResidueInterfaceDataset(val_seqs, val_labels, tokenizer))
    test_dataset = ResidueInterfaceDataset(test_seqs, test_labels, tokenizer)

    # -------------------------------
    # Compute positive weight for class imbalance
    # -------------------------------
    flat_labels = np.concatenate(train_labels)
    num_pos = (flat_labels == 1).sum()
    num_neg = (flat_labels == 0).sum()

    # Convert weight to standard Python float for JSON serialization in config
    pos_weight_val = [float(num_neg / (num_pos + 1e-6))]

    # -------------------------------
    # One independent run per seed
    # -------------------------------
    all_test_metrics = []
    prediction_files = {}
    for seed in seeds:
        print(f"\n{'='*70}\nSeed {seed} ({seeds.index(seed) + 1}/{len(seeds)})\n{'='*70}",
              flush=True)
        if cross_validate:
            test_metrics, preds_path = run_cross_validation(
                args, seed, train_seqs, train_labels, test_dataset, tokenizer,
                test_protein_ids, test_seqs, dataset_name, model_output_root,
                results_output_dir, predictions_dir,
            )
        else:
            test_metrics, preds_path, _artefacts = run_seed(
                args, seed,
                (train_dataset, val_dataset, test_dataset),
                pos_weight_val, tokenizer, test_protein_ids, test_seqs,
                dataset_name, model_output_root, results_output_dir, predictions_dir,
            )
        row = {"seed": seed}
        row.update({k: v for k, v in test_metrics.items() if isinstance(v, (int, float))})
        all_test_metrics.append(row)
        prediction_files[seed] = preds_path

    # -------------------------------
    # Mean +/- SD across seeds
    # -------------------------------
    # One file per seed, so that one SLURM job per seed does not overwrite the
    # others, and one pooled file rebuilt from every seed found on disk.
    for row in all_test_metrics:
        pd.DataFrame([row]).to_csv(
            os.path.join(results_output_dir,
                         f"test_metrics_per_seed_ft_{dataset_name}_seed{row['seed']}.csv"),
            index=False)

    seeds_df = collect_seed_metrics(results_output_dir, dataset_name)
    per_seed_path = os.path.join(results_output_dir, f"test_metrics_per_seed_ft_{dataset_name}.csv")
    seeds_df.to_csv(per_seed_path, index=False)

    metric_cols = [c for c in seeds_df.columns if c != "seed"]
    summary = pd.DataFrame({
        "metric": metric_cols,
        "mean": [seeds_df[c].mean() for c in metric_cols],
        "std": [seeds_df[c].std(ddof=1) for c in metric_cols],
        "n_seeds": len(seeds_df),
    })
    summary_path = os.path.join(results_output_dir, f"test_metrics_summary_ft_{dataset_name}.csv")
    summary.to_csv(summary_path, index=False)

    print(f"\nPer-seed test metrics: {per_seed_path}", flush=True)
    print(f"Mean ± SD across seeds: {summary_path}", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(
        "\nWhen all the seeds have ended, from the repository root: "
        f"sbatch finetuning/slurm/run_statistics.slurm {dataset_name}",
        flush=True,
    )


# run
if __name__ == "__main__":
    main()
