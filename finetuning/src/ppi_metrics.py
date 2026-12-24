#!/usr/bin/env python3
import glob
import os
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

METRIC_ORDER = ["accuracy", "precision", "recall", "f1", "roc_auc", "mcc", "auprc"]
METRIC_LABELS = {
    "accuracy": "ACC",
    "precision": "Prec.",
    "recall": "Rec.",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "mcc": "MCC",
    "auprc": "AUPRC",
}
# Metrics that do not depend on the probability cutoff.
THRESHOLD_FREE = {"roc_auc", "auprc"}

REQUIRED_COLUMNS = {"protein_id", "residue_index", "label", "prob"}


# -------------------------------
# Metrics
# -------------------------------
def threshold_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    """Confusion-matrix metrics, computed from counts for speed."""
    preds = probs > threshold
    pos = labels == 1
    tp = float(np.count_nonzero(preds & pos))
    fp = float(np.count_nonzero(preds & ~pos))
    fn = float(np.count_nonzero(~preds & pos))
    tn = float(np.count_nonzero(~preds & ~pos))

    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else np.nan
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = (tp * tn - fp * fn) / np.sqrt(denom) if denom > 0 else 0.0

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "mcc": mcc}


def ranking_metrics(labels: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Cutoff-free metrics."""
    if labels.min() == labels.max():
        return {"roc_auc": np.nan, "auprc": np.nan}
    return {
        "roc_auc": roc_auc_score(labels, probs),
        "auprc": average_precision_score(labels, probs),
    }


def all_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float,
                metrics: Optional[Iterable[str]] = None) -> Dict[str, float]:
    """
    Every metric of the paper. `metrics` restricts the computation, which
    matters inside the bootstrap because ROC-AUC and AUPRC need a sort.
    """
    wanted = set(metrics) if metrics is not None else set(METRIC_ORDER)
    out = {}
    if wanted - THRESHOLD_FREE:
        out.update(threshold_metrics(labels, probs, threshold))
    if wanted & THRESHOLD_FREE:
        out.update(ranking_metrics(labels, probs))
    return {k: v for k, v in out.items() if k in wanted}


# -------------------------------
# Loading
# -------------------------------
def seed_from_name(path: str, default: Optional[int] = None) -> int:
    """Return the seed written in a file name (seed<N>), else the default."""
    m = re.search(r"seed[_-]?(\d+)", os.path.basename(path))
    if m:
        return int(m.group(1))
    if default is not None:
        return default
    raise ValueError(
        f"Cannot read a seed from the file name: {path}. "
        "Name the files like preds_<tag>_<dataset>_seed<N>.csv."
    )


NO_LABEL_NOTE = (
    "A prediction file written for a test set with no ground truth has no 'label' "
    "column, so it cannot be scored: use it for the predicted probabilities only."
)


def load_prediction_file(path: str) -> pd.DataFrame:
    """Read a per-residue prediction file, sorted by protein and residue."""
    df = pd.read_csv(path)
    if {"pdb_id", "sequence"} <= set(df.columns) and "residue_index" not in df.columns:
        raise SystemExit(
            f"{path} is the one-row-per-chain file. The analysis needs the per-residue "
            "one, written beside it with _residues in the name:\n"
            f"    {path.replace('.csv', '_residues.csv')}"
        )
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        hint = ("\n" + NO_LABEL_NOTE) if missing == {"label"} else ""
        raise SystemExit(f"{path} is missing column(s): {sorted(missing)}{hint}")
    return df.sort_values(["protein_id", "residue_index"], kind="mergesort").reset_index(drop=True)


def dataset_from_prediction_name(path: str) -> Optional[str]:
    """preds_<tag>_<dataset>_seed<N>.csv -> <dataset>, else None."""
    m = re.match(r"preds_[^_]+_(.+)_seed[_-]?\d+\.csv$", os.path.basename(path))
    return m.group(1) if m else None


def resolve_dataset(requested: Optional[str], available: Iterable[str],
                    where: str = "on disk") -> Optional[str]:
    """
    Match a dataset name leniently, so "BioLiP-3433" finds the files written as
    "BioLiP-3433_train". Exact wins; then case-insensitive exact; then a unique
    substring match. Ambiguity is refused rather than guessed.
    """
    available = sorted(set(available))
    if not requested:
        return None
    if requested in available:
        return requested

    lowered = requested.lower()
    exact_ci = [d for d in available if d.lower() == lowered]
    if len(exact_ci) == 1:
        print(f"Dataset {requested!r} matched {exact_ci[0]!r}")
        return exact_ci[0]

    partial = [d for d in available if lowered in d.lower()]
    if len(partial) == 1:
        print(f"Dataset {requested!r} matched {partial[0]!r}")
        return partial[0]
    if len(partial) > 1:
        raise SystemExit(
            f"Dataset {requested!r} is ambiguous {where}; it matches:\n"
            + "\n".join(f"    {d}" for d in partial)
            + "\nGive a name that picks exactly one."
        )
    raise SystemExit(
        f"No dataset matching {requested!r} {where}. Available:\n"
        + ("\n".join(f"    {d}" for d in available) if available else "    (none)")
    )


def load_runs(pattern: str, name: str, allow_single: bool = False,
              dataset: Optional[str] = None) -> Dict[int, pd.DataFrame]:
    """Load the prediction files that match a pattern, as {seed: dataframe}."""
    files = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        raise SystemExit(f"No {name} prediction file matches {pattern!r}")

    if dataset:
        found = [d for d in map(dataset_from_prediction_name, files) if d]
        resolved = resolve_dataset(dataset, found, where=f"in {pattern!r}") if found else None
        # A file with no dataset in its name is kept: the frozen baseline is
        # typically a single preds_frozen.csv with nothing to disambiguate.
        kept = [f for f in files
                if dataset_from_prediction_name(f) in (resolved, None)]
        if not kept:
            raise SystemExit(
                f"No {name} prediction file for dataset {dataset!r} in {pattern!r}."
            )
        files = kept
    else:
        found = sorted({d for d in map(dataset_from_prediction_name, files) if d})
        if len(found) > 1:
            raise SystemExit(
                f"{name}: {len(found)} training sets found in {pattern!r}: "
                + ", ".join(found)
                + ".\nPooling seeds across training sets would make the mean, the SD and "
                "the best-seed pick meaningless, so pick one explicitly:\n"
                + "\n".join(f"    ./run_analysis.sh {d}" for d in found)
            )

    runs = {}
    for path in files:
        seed = seed_from_name(path, default=0 if allow_single else None)
        if seed in runs:
            raise SystemExit(
                f"Two {name} files share seed {seed}: {os.path.basename(runs[seed][1])} and "
                f"{os.path.basename(path)}. Check {pattern!r}."
            )
        df = load_prediction_file(path)
        runs[seed] = (df, path)
        print(
            f"  {name} seed {seed}: {len(df)} residues, "
            f"{df['protein_id'].nunique()} proteins ({os.path.basename(path)})"
        )
    # Callers want {seed: dataframe}; the paths were only kept for the error above.
    runs = {seed: df for seed, (df, _path) in runs.items()}
    return runs


def normalise_keys(df: pd.DataFrame) -> pd.DataFrame:
    """
    protein_id as text and residue_index as a whole number, so two files that
    merely store the key differently still join. A numeric accession read as
    int64 in one file and as a string in another would otherwise share nothing.
    """
    out = df.copy()
    out["protein_id"] = out["protein_id"].astype(str).str.strip()
    out["residue_index"] = pd.to_numeric(out["residue_index"], errors="coerce").astype("Int64")
    return out


def describe_key_mismatch(reference_key: str, reference: pd.DataFrame, key: str,
                          df: pd.DataFrame) -> str:
    """Why the join found nothing: say it in terms of the two files' keys."""
    left_ids = set(reference["protein_id"])
    right_ids = set(df["protein_id"])
    shared = left_ids & right_ids
    lines = [
        f"  {reference_key}: {len(left_ids)} protein id(s), e.g. "
        + ", ".join(sorted(left_ids)[:3]),
        f"  {key}: {len(right_ids)} protein id(s), e.g. "
        + ", ".join(sorted(right_ids)[:3]),
        f"  ids in common: {len(shared)}",
    ]
    if shared:
        left_range = reference.groupby("protein_id")["residue_index"].agg(["min", "max"])
        right_range = df.groupby("protein_id")["residue_index"].agg(["min", "max"])
        example = sorted(shared)[0]
        lines += [
            f"  the ids match, so it is residue_index: {example} runs "
            f"{left_range.loc[example, 'min']}..{left_range.loc[example, 'max']} in "
            f"{reference_key} and {right_range.loc[example, 'min']}.."
            f"{right_range.loc[example, 'max']} in {key}",
            "  (one file is 0-based and the other 1-based, or they were written for "
            "different sequences)",
        ]
    else:
        lines += [
            "  no protein id is shared, so the two files were written for different "
            "test sets, or with a different --id_column.",
            "  protein_id is the accession read from the test CSV. A file written "
            "before that change is keyed by sequence hash and will not join; "
            "src/predict.py --relabel rewrites the key.",
        ]
    return "\n".join(lines)


def protein_fingerprints(df: pd.DataFrame) -> Tuple[list, dict]:
    """
    One fingerprint per protein: its length and its ground-truth labels, in
    file order. Two files written for the same test set give the same
    fingerprints whatever they called the proteins.
    """
    order, prints = [], {}
    for protein_id, group in df.groupby("protein_id", sort=False):
        group = group.sort_values("residue_index", kind="mergesort")
        order.append(protein_id)
        prints[protein_id] = (len(group), group["label"].to_numpy(dtype=np.int8).tobytes())
    return order, prints


def reconcile_ids(reference: pd.DataFrame, df: pd.DataFrame, reference_key: str,
                  key: str) -> Optional[pd.DataFrame]:
    """Rename the proteins of df after the reference when both hold the same proteins."""
    left_order, left_prints = protein_fingerprints(reference)
    right_order, right_prints = protein_fingerprints(df)
    if len(left_order) != len(right_order):
        return None

    buckets = defaultdict(list)
    for name in left_order:
        buckets[left_prints[name]].append(name)
    mapping = {}
    for name in right_order:
        candidates = buckets.get(right_prints[name])
        if not candidates:
            return None
        mapping[name] = candidates.pop(0)
    if any(candidates for candidates in buckets.values()):
        return None

    renamed = df.copy()
    renamed["protein_id"] = renamed["protein_id"].map(mapping)
    print(f"  {key}: its {len(mapping)} proteins are named differently from "
          f"{reference_key} (e.g. {right_order[0]!r} is {mapping[right_order[0]]!r}); "
          "matched on length and ground-truth labels, and renamed for this run only. "
          "The files on disk are not changed.")
    return renamed


def align_on_residues(
        named_frames: List[Tuple[str, pd.DataFrame]]
) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, np.ndarray]]:
    """
    Align several prediction tables on (protein_id, residue_index), which does
    not assume they were written in the same run or in the same order.

    `named_frames` is a list of (key, dataframe). Returns
    (labels, protein group index arrays, {key: probs}).
    """
    keys = [k for k, _ in named_frames]
    named_frames = [(key, normalise_keys(df)) for key, df in named_frames]
    reference_key, reference = named_frames[0]

    merged = reference[["protein_id", "residue_index", "label"]].copy()
    probs = {}
    for key, df in named_frames:
        joined = merged.merge(
            df[["protein_id", "residue_index", "label", "prob"]],
            on=["protein_id", "residue_index"],
            how="inner",
            suffixes=("", "_other"),
        )
        if len(joined) != len(merged) and not joined.shape[0]:
            # Same proteins under different names? Match them up and retry once.
            renamed = reconcile_ids(merged, df, reference_key, key)
            if renamed is not None:
                df = renamed
                joined = merged.merge(
                    df[["protein_id", "residue_index", "label", "prob"]],
                    on=["protein_id", "residue_index"],
                    how="inner",
                    suffixes=("", "_other"),
                )
        if len(joined) != len(merged):
            raise SystemExit(
                f"{key} covers {len(df)} residues but shares only {len(joined)} with "
                f"{reference_key} ({len(merged)}). The comparison needs the same test "
                "residues on both sides.\n"
                + describe_key_mismatch(reference_key, merged, key, df)
            )
        if not np.array_equal(joined["label"].to_numpy(), joined["label_other"].to_numpy()):
            raise SystemExit(f"{key} has different ground-truth labels than {reference_key}.")
        probs[key] = joined["prob"].to_numpy().astype(np.float64)

    labels = merged["label"].to_numpy().astype(np.int8)

    # Contiguous blocks of residues, one per protein: the bootstrap unit.
    protein_ids = merged["protein_id"].to_numpy()
    boundaries = np.flatnonzero(protein_ids[1:] != protein_ids[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(protein_ids)]))
    groups = [np.arange(s, e) for s, e in zip(starts, ends)]

    print(
        f"{len(labels)} residues over {len(groups)} test proteins, "
        f"{int(labels.sum())} positives ({100 * labels.mean():.1f}%), "
        f"aligned across {len(keys)} prediction file(s)"
    )
    return labels, groups, probs


# -------------------------------
# Formatting
# -------------------------------
def fmt_mean_sd(values: Iterable[float], digits: int = 3) -> str:
    """Format values as 'mean ± SD' (the value itself when there is only one)."""
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.nanmean(values):.{digits}f} ± {np.nanstd(values, ddof=1):.{digits}f}"


def fmt_ci(lo: Optional[float], hi: Optional[float], digits: int = 3) -> str:
    """Format a confidence interval, with a dash when it is undefined."""
    if lo is None or hi is None or (isinstance(lo, float) and np.isnan(lo)):
        return "—"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Return a dataframe as a LaTeX table."""
    cols = "l" + "c" * (df.shape[1] - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\hline",
        " & ".join(str(c) for c in df.columns) + " \\\\",
        "\\hline",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v).replace("±", "$\\pm$") for v in row.tolist()) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


TABLE_FORMATS = ["csv", "tex", "md"]


def write_table(df: pd.DataFrame, out_dir: str, stem: str, caption: str, label: str,
                formats: Optional[List[str]] = None) -> None:
    """Write a table as csv, tex and md files (those in formats) and print it."""
    os.makedirs(out_dir, exist_ok=True)
    wanted = [f.strip().lower() for f in (formats or TABLE_FORMATS)]
    if "csv" in wanted:
        df.to_csv(os.path.join(out_dir, f"{stem}.csv"), index=False)
    if "tex" in wanted:
        with open(os.path.join(out_dir, f"{stem}.tex"), "w") as f:
            f.write(to_latex(df, caption, label))
    if "md" in wanted:
        try:  # markdown export needs `tabulate`; skip it silently when absent
            with open(os.path.join(out_dir, f"{stem}.md"), "w") as f:
                f.write(df.to_markdown(index=False))
        except ImportError:
            pass
    print(f"\n{caption}\n{df.to_string(index=False)}\n")
