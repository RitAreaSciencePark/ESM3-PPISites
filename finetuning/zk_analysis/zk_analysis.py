#!/usr/bin/env python3
import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no display on a login node
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ppi_metrics import resolve_dataset, threshold_metrics
from src.prediction_io import format_prob_string

# -------------------------------
# Constants from the notebook
# -------------------------------
FEATURE_TO_AAS = {
    "polar": {"S", "T", "N", "Q", "C"},
    "charged": {"D", "E", "K", "R", "H"},
    "aromatic": {"F", "W", "Y"},
    "hydrophobic": {"A", "V", "I", "L", "M", "P", "F", "Y", "W"},
}
PRIORITY = ["aromatic", "charged", "polar", "hydrophobic"]
CLASS_ORDER = ["hydrophobic", "aromatic", "polar", "charged"]
# Sampled from Figure 5A of the paper, so a rerun drops into the same layout.
CLASS_COLORS = {
    "hydrophobic": "#EFCE19",
    "aromatic": "#9BEF9B",
    "polar": "#53E3D4",
    "charged": "#5A83FF",
}
RSA_COLOR = "#F1AC2E"        # panel B bars
CUTOFF_COLOR = "black"       # panel B cutoff line
SCATTER_COLOR = "#4C78A8"    # panel C points, drawn at alpha 0.6
DENSITY_COLOR = "purple"     # panel D points, drawn at alpha 0.55
PAPER_YLIM = (2.8, 3.8)
LOG_ODDS_EPS = 0.5
EXPOSURE_CUTOFF = 0.20

CUTOFF = 0.7

MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 223.0, "GLU": 225.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}


def assign_feature(aa: Any) -> str:
    """Return the feature class of an amino acid letter ("other" when it has none)."""
    if pd.isna(aa):
        return "other"
    aa = str(aa).strip().upper()
    for feat in PRIORITY:
        if aa in FEATURE_TO_AAS[feat]:
            return feat
    return "other"


def parse_positions(value: Any) -> Set[int]:
    """'3, 7, 11' -> {3, 7, 11}; blanks and NaN give an empty set."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return set()
    out = set()
    for part in text.split(","):
        part = part.strip()
        if part and part.lower() != "nan":
            out.add(int(part))
    return out


# -------------------------------
# Building the evaluation table from the package's predictions
# -------------------------------
def build_eval_table(predictions_path: str, test_file: str, dataset_type: str,
                     id_column: Optional[str], threshold: float) -> pd.DataFrame:
    """
    Turn per-residue predictions into the per-protein table the notebook used:
    one row per protein with its sequence, its true and predicted interacting
    positions, its F1 and MCC, and the two interacting-residue densities.
    """
    from src.data_utils import load_biodl_dataset
    from src.prediction_io import protein_ids_from_sequences, read_id_column

    preds = pd.read_csv(predictions_path)
    if {"pdb_id", "sequence"} <= set(preds.columns) and "residue_index" not in preds.columns:
        raise SystemExit(
            f"{predictions_path} is the one-row-per-chain file. Figure 5 needs the "
            "per-residue one, written beside it with _residues in the name."
        )
    needed = {"protein_id", "residue_index", "label", "prob"}
    missing = needed - set(preds.columns)
    if missing == {"label"}:
        raise SystemExit(
            f"{predictions_path} has no 'label' column: it was written for a test set "
            "with no ground truth. Figure 5 compares predictions against the true "
            "interface, so it needs a labelled test set."
        )
    if missing:
        raise SystemExit(f"{predictions_path} is missing column(s): {sorted(missing)}")

    test_seqs, _test_labels = load_biodl_dataset(test_file, dataset_type=dataset_type)
    id_list = read_id_column(test_file, id_column, len(test_seqs))

    # protein_id in a prediction file is the identifier from the test CSV.
    protein_ids = protein_ids_from_sequences(test_seqs, id_list)
    predicted_ids = set(preds["protein_id"].astype(str))
    unknown = predicted_ids - set(protein_ids)

    if unknown:
        # Files written before the identifier was carried through are keyed by
        # sha1(sequence)[:12]. Say so and name the one command that fixes them,
        # rather than quietly joining on something the structures do not use.
        import hashlib
        legacy = {hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:12] for s in test_seqs}
        if len(predicted_ids & legacy) > len(predicted_ids) / 2:
            raise SystemExit(
                f"{os.path.basename(predictions_path)} is keyed by sequence hash, not by "
                f"the protein identifier. Rewrite the key once, without re-running the "
                f"model:\n"
                f"    python src/predict.py --relabel {predictions_path} \\\n"
                f"        --test_file {test_file} --in_place\n"
                "The predicted probabilities are untouched; only protein_id changes."
            )
        raise SystemExit(
            f"{len(unknown)} of {len(predicted_ids)} proteins in "
            f"{os.path.basename(predictions_path)} are not in {test_file}, e.g. "
            f"{', '.join(sorted(map(str, unknown))[:3])}. Is this the test file the "
            "model was evaluated on?"
        )

    chosen_keys = protein_ids
    display_ids = protein_ids

    if len(predicted_ids) < len(test_seqs):
        print(f"⚠️  {len(predicted_ids)} proteins predicted but {len(test_seqs)} in "
              f"{os.path.basename(test_file)}: {len(test_seqs) - len(predicted_ids)} are "
              "missing from the predictions. Check whether the dataset class dropped them "
              "(sequence length, for instance) before quoting per-protein statistics.")

    sequence_of = dict(zip(chosen_keys, test_seqs))
    uniprot_of = dict(zip(chosen_keys, display_ids))

    rows = []
    for protein_id, group in preds.groupby("protein_id", sort=False):
        group = group.sort_values("residue_index")
        labels = group["label"].to_numpy().astype(int)
        probs = group["prob"].to_numpy().astype(float)

        if "residue" in group.columns:
            sequence = "".join(group["residue"].astype(str))
            from_file = sequence_of[protein_id]
            if len(from_file) != len(sequence):
                raise SystemExit(
                    f"Protein {protein_id}: {len(sequence)} residues in the prediction "
                    f"file but {len(from_file)} in {test_file}."
                )
        else:
            sequence = sequence_of[protein_id]

        if len(sequence) != len(labels):
            raise SystemExit(
                f"Protein {protein_id}: {len(labels)} predicted residues but the sequence in "
                f"{test_file} has {len(sequence)}. Is --test_file the one the model was "
                "evaluated on?"
            )

        predicted = probs > threshold
        scores = threshold_metrics(labels, probs, threshold)
        true_positions = (np.flatnonzero(labels == 1) + 1)
        pred_positions = (np.flatnonzero(predicted) + 1)

        rows.append({
            "uniprot_id": uniprot_of[protein_id],
            "protein_id": protein_id,
            "sequence": ",".join(sequence),
            "hotspot_true": ",".join(map(str, true_positions)),
            "hotspot_pred": ",".join(map(str, pred_positions)),
            "f1_score": scores["f1"],
            "mcc": scores["mcc"],
            "hotspot_density_true": len(true_positions) / len(labels),
            "hotspot_density_pred": len(pred_positions) / len(labels),
            "length": len(labels),
            "probabilities": format_prob_string(probs),
            "threshold": threshold,
        })

    table = pd.DataFrame(rows)
    print(f"Built an evaluation table for {len(table)} proteins at cutoff {threshold}")
    return table


def chain_file_columns(path: str) -> Optional[Dict[str, str]]:
    """The per-chain file's own column names, or None when it is not one."""
    try:
        columns = {str(c).strip().lower(): c for c in pd.read_csv(path, nrows=0).columns}
    except Exception:  # noqa: BLE001
        return None
    if "probabilities" not in columns or "sequence" not in columns:
        return None
    for name in ("id", "protein_id", "uniprot_id", "chain_id", "complex"):
        if name in columns:
            return {"id": columns[name], "sequence": columns["sequence"],
                    "probabilities": columns["probabilities"]}
    raise SystemExit(
        f"{path} has a 'probabilities' column but no id column. Columns present: "
        + ", ".join(map(str, columns.values()))
    )


def parse_probability_vector(text: str, where: str) -> np.ndarray:
    """'0.86 0.79 ...' or '0.86,0.79,...' -> a float array."""
    pieces = str(text).replace(",", " ").split()
    try:
        return np.asarray([float(piece) for piece in pieces], dtype=float)
    except ValueError as problem:
        raise SystemExit(f"{where}: the probabilities are not all numbers ({problem})")


def build_eval_table_from_chains(predictions_path: str, test_file: str, dataset_type: str,
                                 id_column: Optional[str], threshold: float,
                                 columns: Dict[str, str]) -> pd.DataFrame:
    """Build the per-protein evaluation table from a one-row-per-chain predictions file."""
    from src.data_utils import load_biodl_dataset
    from src.prediction_io import protein_ids_from_sequences, read_id_column

    preds = pd.read_csv(predictions_path, dtype=str)
    test_seqs, test_labels = load_biodl_dataset(test_file, dataset_type=dataset_type)
    if test_labels is None:
        raise SystemExit(
            f"{test_file} has no labels. Figure 5 compares the predictions against the "
            "true interface, so it needs a labelled test set."
        )
    ids = protein_ids_from_sequences(
        test_seqs, read_id_column(test_file, id_column, len(test_seqs)))
    labels_of = {str(i): np.asarray(lab, dtype=int) for i, lab in zip(ids, test_labels)}
    sequence_of = dict(zip(map(str, ids), test_seqs))

    rows, unknown = [], []
    for _, row in preds.iterrows():
        protein_id = str(row[columns["id"]]).strip()
        sequence = "".join(str(row[columns["sequence"]]).split(","))
        sequence = "".join(sequence.split())
        probs = parse_probability_vector(row[columns["probabilities"]],
                                         f"protein {protein_id}")
        if len(probs) != len(sequence):
            raise SystemExit(
                f"Protein {protein_id}: {len(probs)} probabilities for {len(sequence)} "
                "residues in the same row."
            )
        if protein_id not in labels_of:
            unknown.append(protein_id)
            continue
        labels = labels_of[protein_id]
        if len(labels) != len(probs):
            raise SystemExit(
                f"Protein {protein_id}: {len(probs)} predicted residues but "
                f"{len(labels)} in {test_file}. Is --test_file the set this was "
                "predicted on?"
            )
        expected = "".join(str(piece) for piece in sequence_of[protein_id])
        if expected.replace(",", "") != sequence:
            raise SystemExit(
                f"Protein {protein_id}: the sequence in {os.path.basename(predictions_path)} "
                f"differs from the one in {os.path.basename(test_file)}."
            )

        predicted = probs > threshold
        scores = threshold_metrics(labels, probs, threshold)
        true_positions = np.flatnonzero(labels == 1) + 1
        pred_positions = np.flatnonzero(predicted) + 1
        rows.append({
            "uniprot_id": protein_id,
            "protein_id": protein_id,
            "sequence": ",".join(sequence),
            "hotspot_true": ",".join(map(str, true_positions)),
            "hotspot_pred": ",".join(map(str, pred_positions)),
            "f1_score": scores["f1"],
            "mcc": scores["mcc"],
            "hotspot_density_true": len(true_positions) / len(labels),
            "hotspot_density_pred": len(pred_positions) / len(labels),
            "length": len(labels),
            "probabilities": format_prob_string(probs),
            "threshold": threshold,
        })

    if unknown:
        raise SystemExit(
            f"{len(unknown)} protein(s) in {os.path.basename(predictions_path)} are not in "
            f"{test_file}, e.g. {', '.join(unknown[:3])}. Is --test_file the set the model "
            "was run on, and --id_column the column its ids come from?"
        )
    if not rows:
        raise SystemExit(f"No usable row in {predictions_path}.")

    table = pd.DataFrame(rows)
    print(f"Built an evaluation table for {len(table)} proteins at cutoff {threshold} "
          f"from the per-chain file")
    return table




def predictions_for_dataset(output_dir: str, dataset: Optional[str],
                            seed: Optional[int]) -> Tuple[str, str, int]:
    """Locate the prediction file: the given seed, else the best-validation one."""
    predictions_dir = os.path.join(output_dir, "predictions")
    import glob

    available = sorted(glob.glob(os.path.join(predictions_dir, "preds_ft_*_seed*.csv")))
    if not available:
        raise SystemExit(f"No prediction file in {predictions_dir}. Has the training finished?")

    from src.ppi_metrics import dataset_from_prediction_name, seed_from_name

    datasets = [d for d in map(dataset_from_prediction_name, available) if d]
    if dataset:
        resolved = resolve_dataset(dataset, datasets, where=f"in {predictions_dir}")
    elif len(set(datasets)) == 1:
        resolved = datasets[0]
    else:
        raise SystemExit(
            f"{len(set(datasets))} training sets in {predictions_dir}: "
            + ", ".join(sorted(set(datasets)))
            + "\nPick one with --dataset."
        )

    if seed is None:
        # The seed chosen on validation by select_best_seed.py.
        best_json = os.path.join(output_dir, f"best_model_{resolved}.json")
        if os.path.exists(best_json):
            with open(best_json) as f:
                seed = json.load(f)["best_seed"]
            print(f"Using the best-validation seed {seed} from {best_json}")
        else:
            raise SystemExit(
                f"{best_json} not found, so the best seed is unknown.\n"
                "The simplest fix is to name the prediction file instead of letting "
                "this script look one up:\n"
                "    python src/zk_analysis.py --predictions <predictions.csv> "
                "--test_file <test.csv> --rsa_file <rsa.csv> --out <figure.png>\n"
                f"Otherwise pass --seed, or run:  python src/select_best_seed.py "
                f"--output_dir {output_dir} --dataset {resolved}"
            )

    for path in available:
        if dataset_from_prediction_name(path) == resolved and seed_from_name(path) == int(seed):
            return path, resolved, int(seed)
    raise SystemExit(
        f"No prediction file for dataset {resolved!r} seed {seed} in {predictions_dir}")


# -------------------------------
# Panel A: log-odds ratio by biochemical class
# -------------------------------
def amino_acid_metrics(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per amino acid, count TP/TN/FP/FN over every residue of every protein."""
    aa_counts = defaultdict(lambda: {"TP": 0, "TN": 0, "FP": 0, "FN": 0})

    for _, row in data.iterrows():
        amino_acids = [aa.strip() for aa in str(row["sequence"]).split(",") if aa.strip()]
        true_set = parse_positions(row.get("hotspot_true"))
        pred_set = parse_positions(row.get("hotspot_pred"))

        for pos, aa in enumerate(amino_acids, start=1):
            is_true = pos in true_set
            is_pred = pos in pred_set
            if is_true and is_pred:
                aa_counts[aa]["TP"] += 1
            elif is_pred:
                aa_counts[aa]["FP"] += 1
            elif is_true:
                aa_counts[aa]["FN"] += 1
            else:
                aa_counts[aa]["TN"] += 1

    metrics_df = pd.DataFrame(
        [{"Aminoacido": aa, **aa_counts[aa]} for aa in sorted(aa_counts)]
    )
    metrics_df["Feature"] = metrics_df["Aminoacido"].apply(assign_feature)
    metrics_df["LogOddsRatio"] = np.log(
        ((metrics_df["TP"] + LOG_ODDS_EPS) * (metrics_df["TN"] + LOG_ODDS_EPS))
        / ((metrics_df["FP"] + LOG_ODDS_EPS) * (metrics_df["FN"] + LOG_ODDS_EPS))
    )
    # Per-amino-acid precision/recall/F1, useful for the response letter.
    metrics_df["Precision"] = (
        metrics_df["TP"] / (metrics_df["TP"] + metrics_df["FP"]).replace(0, np.nan))
    metrics_df["Recall"] = (
        metrics_df["TP"] / (metrics_df["TP"] + metrics_df["FN"]).replace(0, np.nan))
    metrics_df["F1"] = (2 * metrics_df["Precision"] * metrics_df["Recall"]
                        / (metrics_df["Precision"] + metrics_df["Recall"]))
    metrics_df["Total"] = metrics_df[["TP", "TN", "FP", "FN"]].sum(axis=1)

    class_df = (
        metrics_df.groupby("Feature")["LogOddsRatio"]
        .agg(["mean", "std"])
        .reindex(CLASS_ORDER)
        .reset_index()
    )
    return metrics_df, class_df


# -------------------------------
# Panel B: RSA of the predicted interface residues
# -------------------------------
def hotspot_rsa_from_file(data: pd.DataFrame, rsa_file: str, match_on: str) -> List[float]:
    """
    RSA of every predicted interface residue, read from the CSV written by
    extract_rsa.py on the machine that holds the structures. No Biopython and
    no PDB files needed here.
    """
    table = pd.read_csv(rsa_file)
    needed = {"protein_id", "rsa", match_on}
    missing = needed - set(table.columns)
    if missing:
        raise SystemExit(
            f"{rsa_file} is missing column(s): {sorted(missing)}. "
            "It should be the output of src/extract_rsa.py."
        )

    lookup = {}
    for protein_id, group in table.groupby("protein_id", sort=False):
        lookup[str(protein_id)] = dict(zip(group[match_on].astype(int), group["rsa"]))

    values = []
    matched_proteins = 0
    missing_proteins = set()
    missing_positions = 0
    for _, row in data.iterrows():
        protein_id = str(row["uniprot_id"])
        positions = lookup.get(protein_id)
        if positions is None:
            missing_proteins.add(protein_id)
            continue
        matched_proteins += 1
        for pos in parse_positions(row.get("hotspot_pred")):
            rsa = positions.get(pos)
            if rsa is None:
                missing_positions += 1
            else:
                values.append(float(rsa))

    print(f"RSA from {rsa_file}: {len(values)} predicted residues over "
          f"{matched_proteins} protein(s), matched on {match_on}")
    if missing_proteins:
        example = sorted(missing_proteins)[:3]
        print(f"   ⚠️  {len(missing_proteins)} protein(s) absent from the RSA file, e.g. "
              f"{', '.join(example)}. Do the ids match --id_column and extract_rsa.py's "
              "--suffix?")
    if missing_positions:
        print(f"   ⚠️  {missing_positions} predicted position(s) not found in the structures. "
              f"If the structures do not number residues from 1, try "
              f"--rsa_match residue_index.")
    return values


def hotspot_rsa(data: pd.DataFrame, pdb_dir: str, pdb_pattern: str,
                cache_file: Optional[str]) -> List[float]:
    """
    RSA of every predicted interface residue, from the predicted structures.
    Each PDB is parsed once. Cached to `cache_file`, which makes later runs
    instant; delete it to recompute.
    """
    if cache_file and os.path.exists(cache_file):
        print(f"📦 Loading cached RSA values from {cache_file}")
        return np.load(cache_file).tolist()

    if not pdb_dir or not os.path.isdir(pdb_dir):
        print(f"⏭️  No structure directory at {pdb_dir!r}: skipping panel B (RSA).")
        return []

    try:
        from Bio.PDB import PDBParser
        from Bio.PDB.SASA import ShrakeRupley
    except ImportError:
        print("⏭️  Biopython is not installed: skipping panel B (RSA). "
              "`pip install biopython` to enable it.")
        return []

    parser = PDBParser(QUIET=True)
    shrake = ShrakeRupley()
    values = []

    valid = data[data["hotspot_pred"].notna()
                 & (data["hotspot_pred"].astype(str).str.strip() != "")]
    grouped = valid.groupby("uniprot_id")
    total = len(grouped)
    print(f"🔬 Computing SASA for {total} structures in {pdb_dir}")

    missing = 0
    for count, (uniprot_id, group) in enumerate(grouped, start=1):
        pdb_path = os.path.join(pdb_dir, pdb_pattern.format(id=uniprot_id))
        if not os.path.exists(pdb_path):
            missing += 1
            continue
        try:
            structure = parser.get_structure(str(uniprot_id), pdb_path)
            shrake.compute(structure)
            residues = {res.get_id()[1]: res
                        for model in structure for chain in model for res in chain}
        except Exception as exc:  # noqa: BLE001
            print(f"   ⚠️  {os.path.basename(pdb_path)}: {exc}")
            continue

        for _, row in group.iterrows():
            for pos in parse_positions(row["hotspot_pred"]):
                res = residues.get(pos)
                if res is None:
                    continue
                resname = res.get_resname().upper()
                if resname not in MAX_ASA:
                    continue
                sasa = sum(getattr(atom, "sasa", 0.0) for atom in res.get_atoms())
                values.append(sasa / MAX_ASA[resname])

        if count % 50 == 0 or count == total:
            print(f"   {count}/{total} structures", flush=True)

    if missing:
        print(f"   ⚠️  {missing} structure(s) not found in {pdb_dir} "
              f"(expected {pdb_pattern.format(id='<id>')})")
    if values and cache_file:
        np.save(cache_file, np.array(values))
        print(f"📦 Cached {len(values)} RSA values to {cache_file}")
    return values


# -------------------------------
# The figure
# -------------------------------
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, PANEL_SIZE, ANNOT_SIZE = 10, 9.5, 8.5, 11, 8.5


def log_odds_limits(values: Any) -> Tuple[float, float]:
    """Fit the bars with a margin, so the shortest one stays visible."""
    lo, hi = float(np.min(values)), float(np.max(values))
    span = hi - lo
    pad = 0.35 * span if span > 1e-9 else max(0.1 * abs(hi), 0.1)
    return lo - pad, hi + 0.55 * pad


def panel_log_odds(ax: Any, class_df: pd.DataFrame, paper_ylim: Any) -> None:
    """Draw the log-odds ratio of every amino acid class."""
    present = class_df.dropna(subset=["mean"])
    if present.empty:
        ax.text(0.5, 0.5, "no residues to score", transform=ax.transAxes,
                ha="center", va="center", fontsize=TICK_SIZE, color="gray")
        ax.set_ylabel("Log-odds ratio", fontsize=LABEL_SIZE)
        ax.set_title("Log-odds Ratio by Class", fontsize=TITLE_SIZE)
        return
    colors = [CLASS_COLORS[c] for c in present["Feature"]]
    bar_width = 0.2
    x = np.arange(len(present)) * bar_width - (len(present) - 1) * bar_width / 2

    ax.bar(x, present["mean"], width=bar_width, color=colors, edgecolor="black",
           linewidth=0.9, zorder=3)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(present["Feature"].str.capitalize(), fontsize=TICK_SIZE,
                       rotation=35, ha="right")
    ax.set_ylabel("Log-odds ratio", fontsize=LABEL_SIZE)
    ax.set_title("Log-odds Ratio by Class", fontsize=TITLE_SIZE)
    padding = 0.35
    ax.set_xlim(x[0] - bar_width / 2 - padding, x[-1] + bar_width / 2 + padding)
    if paper_ylim:
        ax.set_ylim(*PAPER_YLIM)
    else:
        ax.set_ylim(*log_odds_limits(present["mean"].to_numpy()))
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.5, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("black")


# Panel B: how much room is left above the histogram, and over the legend's
# corner (the right part of the x axis) so the legend never sits on a bar.
RSA_HEADROOM = 1.06
LEGEND_X_FROM = 0.5
LEGEND_CLEARANCE = 1.7


def panel_rsa(ax: Any, rsa_values: List[float]) -> None:
    """Draw the histogram of the relative solvent accessibility of the predicted residues."""
    if rsa_values:
        counts, edges, _ = ax.hist(rsa_values, bins=35, color=RSA_COLOR, edgecolor="black",
                                   linewidth=0.5, density=True)
        ax.axvline(EXPOSURE_CUTOFF, color=CUTOFF_COLOR, linestyle=":", linewidth=2.2,
                   label="Consensus cutoff")
        # The histogram fills the panel: a small margin above the tallest bar,
        # and headroom only over the right-hand corner the legend sits in, so an
        # empty right tail (the usual case) costs no empty space at the top.
        tallest = float(counts.max())
        centres = 0.5 * (edges[:-1] + edges[1:])
        under_legend = counts[centres > LEGEND_X_FROM]
        needed = float(under_legend.max()) * LEGEND_CLEARANCE if len(under_legend) else 0.0
        ax.set_ylim(0, max(tallest * RSA_HEADROOM, needed))
        ax.legend(frameon=False, fontsize=TICK_SIZE, loc="upper right",
                  handlelength=1.6, borderaxespad=0.4)
    else:
        ax.text(0.5, 0.5, "no structures available", transform=ax.transAxes,
                ha="center", va="center", fontsize=TICK_SIZE, color="gray")
    ax.set_ylabel("Density", fontsize=LABEL_SIZE)
    ax.set_xlim(0, 1.0)
    ax.set_title("Relative Solvent Accessibility", fontsize=TITLE_SIZE)
    ax.grid(axis="y", linestyle="--", alpha=0.2)


def panel_per_protein(ax: Any, data: pd.DataFrame) -> None:
    """Draw the F1 score against the MCC of every protein."""
    ax.scatter(data["mcc"], data["f1_score"], s=30, color=SCATTER_COLOR,
               edgecolor="black", linewidth=0.4, alpha=0.6)
    ax.set_xlabel("MCC", fontsize=LABEL_SIZE)
    ax.set_ylabel("F1-score", fontsize=LABEL_SIZE)
    ax.set_title("Per-protein Performance", fontsize=TITLE_SIZE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)        # equal units on both axes: the diagonal is 45 degrees
    ax.grid(True, linestyle="--", alpha=0.22)
    ax.plot([0, 1], [0, 1], "--", color="gray")


def panel_density(ax: Any, data: pd.DataFrame) -> Tuple[float, float]:
    """Draw predicted against true interface density; return the Pearson r and p-value."""
    correlation, p_value = pearsonr(data["hotspot_density_pred"], data["hotspot_density_true"])
    ax.scatter(data["hotspot_density_pred"], data["hotspot_density_true"],
               color=DENSITY_COLOR, alpha=0.55, s=35)
    lims = [min(data["hotspot_density_pred"].min(), data["hotspot_density_true"].min()),
            max(data["hotspot_density_pred"].max(), data["hotspot_density_true"].max())]
    ax.plot(lims, lims, linestyle="--", linewidth=1.5, color="black", alpha=0.6)
    margin = 0.04 * (lims[1] - lims[0])
    ax.set_xlim(lims[0] - margin, lims[1] + margin)
    ax.set_ylim(lims[0] - margin, lims[1] + margin)
    ax.set_box_aspect(1)        # same range on both axes, so the diagonal is 45 degrees
    ax.text(0.05, 0.93, f"Pearson r = {correlation:.2f}", transform=ax.transAxes,
            fontsize=ANNOT_SIZE)
    ax.set_title("Per-protein Interacting Residues", fontsize=TITLE_SIZE)
    ax.set_xlabel("Predicted Density", fontsize=LABEL_SIZE)
    ax.set_ylabel("True Density", fontsize=LABEL_SIZE)
    ax.grid(linestyle="--", alpha=0.35)
    return correlation, p_value


def make_figure(data: pd.DataFrame, class_df: pd.DataFrame, rsa_values: List[float],
                out_dir: str, stem: str, paper_ylim: Any, dpi: int,
                combined_only: bool = False) -> Tuple[float, float]:
    """Draw the four-panel figure and return the density correlation and its p-value."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.4), layout="constrained")
    axA, axB, axC, axD = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    label_params = dict(size=PANEL_SIZE, weight="bold", ha="right", va="bottom")

    panel_log_odds(axA, class_df, paper_ylim)
    panel_rsa(axB, rsa_values)
    panel_per_protein(axC, data)
    correlation, p_value = panel_density(axD, data)

    for ax, letter in ((axA, "A"), (axB, "B"), (axC, "C"), (axD, "D")):
        ax.text(-0.10, 1.12, letter, transform=ax.transAxes, **label_params)
        ax.set_box_aspect(1)    # all four panels the same square, as in the paper
        ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, width=0.9, length=3.5)

    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"{path}")
    plt.close(fig)

    # The same panels on their own, for slides or a supplementary figure.
    if combined_only:
        return correlation, p_value
    singles = [
        ("log_odds_by_class", lambda ax: panel_log_odds(ax, class_df, paper_ylim), (5.0, 3.8)),
        ("rsa_distribution", lambda ax: panel_rsa(ax, rsa_values), (6.0, 3.6)),
        ("f1_vs_mcc_scatter", lambda ax: panel_per_protein(ax, data), (4.4, 4.4)),
        ("density_correlation", lambda ax: panel_density(ax, data), (4.4, 4.4)),
    ]
    for name, draw, size in singles:
        single_fig, ax = plt.subplots(figsize=size)
        draw(ax)
        ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, width=0.9, length=3.5)
        single_fig.tight_layout()
        single_fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=dpi, bbox_inches="tight")
        plt.close(single_fig)
    print(f"individual panels in {out_dir}")

    return correlation, p_value


# -------------------------------
# Main
# -------------------------------
def main() -> None:
    """Analyse the ZK448 predictions and draw the figure."""
    parser = argparse.ArgumentParser(description="ZK448 prediction analysis (Figure 5)")

    source = parser.add_argument_group("input: either an evaluation CSV, or predictions")
    source.add_argument("--eval_csv", default=None,
                        help="Per-protein evaluation CSV, the original notebook input")
    source.add_argument("--dataset", default=None,
                        help="Training set to analyse; a partial name is enough")
    source.add_argument("--output_dir", default="results_finetuning",
                        help="The --output_dir train_finetuning.py wrote into")
    source.add_argument("--seed", type=int, default=None,
                        help="Seed to analyse; default is the best-validation seed "
                             "from best_model_<dataset>.json")
    source.add_argument("--predictions", default=None,
                        help="A prediction file, instead of resolving one")
    source.add_argument("--test_file", default=None,
                        help="Test CSV holding the sequences; needed with --predictions "
                             "or --dataset")
    source.add_argument("--dataset_type", default="p", help="Passed to load_biodl_dataset")
    source.add_argument("--id_column", default=None,
                        help="Column of the test CSV holding the protein ids, the same one "
                             "used at training; the structures are looked up by it")

    parser.add_argument("--rsa_file", default=None,
                        help="Per-residue RSA CSV from src/extract_rsa.py, run where the "
                             "structures are. Preferred over --pdb_dir: no Biopython and no "
                             "PDB files needed here.")
    parser.add_argument("--rsa_match", default="residue_number",
                        choices=["residue_number", "residue_index"],
                        help="Column of the RSA file that the predicted positions are "
                             "matched against")
    parser.add_argument("--pdb_dir", default="all_zk488_esm_pdbs",
                        help="Directory of predicted structures, used only when --rsa_file "
                             "is not given")
    parser.add_argument("--pdb_pattern", default="{id}_esm3.pdb",
                        help="File name pattern inside --pdb_dir")
    parser.add_argument("--out", default=None,
                        help="Path of the figure, e.g. figures/combined_evaluation.png. "
                             "It sets the output directory and the file name in one go, "
                             "instead of --out_dir and --stem")
    parser.add_argument("--out_dir", default=None,
                        help="Where figures and tables go (default zk_analysis[_<dataset>])")
    parser.add_argument("--stem", default="combined_evaluation",
                        help="File name of the combined figure")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--paper_ylim", action="store_true",
                        help="Force panel A to the paper's fixed 2.8-3.8 range instead of "
                             "fitting the bars")
    parser.add_argument("--auto_ylim", action="store_true",
                        help=argparse.SUPPRESS)   # now the default; kept so old commands run
    parser.add_argument("--figure_only", action="store_true",
                        help="Write only the combined figure: no evaluation table, no "
                             "per-amino-acid CSVs, no summary.json and no single-panel "
                             "PNGs")
    parser.add_argument("--no_cache", action="store_true",
                        help="Recompute the RSA values instead of using the cache")
    args = parser.parse_args()

    # -------------------------------
    # Load or build the per-protein table
    # -------------------------------
    dataset_label = args.dataset
    if args.eval_csv:
        if not os.path.exists(args.eval_csv):
            raise SystemExit(f"{args.eval_csv} does not exist")
        data = pd.read_csv(args.eval_csv)
        print(f"{len(data)} proteins from {args.eval_csv}")
        required = {"sequence", "hotspot_true", "hotspot_pred", "mcc", "f1_score",
                    "hotspot_density_pred", "hotspot_density_true"}
        missing = required - set(data.columns)
        if missing:
            raise SystemExit(f"{args.eval_csv} is missing column(s): {sorted(missing)}")
        if "uniprot_id" not in data.columns:
            data["uniprot_id"] = data.index.astype(str)

        # The cutoff is applied here, to the probabilities the table carries,
        # so --threshold changes the figure with no re-run of the model.
        was = data["threshold"].iloc[0] if "threshold" in data.columns and len(data) else None
        data, rescored = rescore_at_threshold(data, CUTOFF)
        if rescored:
            print(f"🔁 Re-scored at cutoff {CUTOFF}"
                  + (f" (the file was written at {was})" if was is not None else ""))
        else:
            print(
                f"⚠️  {args.eval_csv} has no 'probabilities' column, so its predicted "
                f"interfaces are fixed at whatever cutoff wrote them and the cutoff "
                f"{CUTOFF} is not applied here. To score at the cutoff, rebuild "
                f"the table from the per-residue predictions:\n"
                f"    python src/zk_analysis.py --predictions <predictions_residues.csv> "
                f"--test_file <test.csv>"
            )
        built_table = None
    else:
        if not args.test_file:
            raise SystemExit(
                "Give --test_file (the sequences) together with --dataset or --predictions, "
                "or use --eval_csv with a table you already have."
            )
        if args.predictions:
            predictions_path = args.predictions
            seed = None
        else:
            predictions_path, dataset_label, seed = predictions_for_dataset(
                args.output_dir, args.dataset, args.seed
            )
        print(f"Predictions: {predictions_path}")
        chain_columns = chain_file_columns(predictions_path)
        if chain_columns:
            print("   one row per chain, with a 'probabilities' column: the cutoff is "
                  f"applied here at {CUTOFF}")
            data = build_eval_table_from_chains(
                predictions_path, args.test_file, args.dataset_type, args.id_column,
                CUTOFF, chain_columns)
        else:
            data = build_eval_table(predictions_path, args.test_file, args.dataset_type,
                                    args.id_column, CUTOFF)
        built_table = data

    if args.out:
        # One path for the figure: its directory and its name, nothing else to set.
        out_dir = os.path.dirname(os.path.abspath(args.out))
        stem = os.path.splitext(os.path.basename(args.out))[0]
        if stem:
            args.stem = stem
    else:
        out_dir = args.out_dir or ("zk_analysis"
                                   + (f"_{dataset_label}" if dataset_label else ""))
    os.makedirs(out_dir, exist_ok=True)

    if built_table is not None and not args.figure_only:
        path = os.path.join(out_dir, "evaluation_results.csv")
        built_table.to_csv(path, index=False)
        print(f"💾 {path}  (reusable with --eval_csv)")

    # -------------------------------
    # Panels
    # -------------------------------
    metrics_df, class_df = amino_acid_metrics(data)
    if not args.figure_only:
        metrics_df.to_csv(os.path.join(out_dir, "amino_acid_metrics.csv"), index=False)
        class_df.to_csv(os.path.join(out_dir, "class_log_odds.csv"), index=False)

    if args.rsa_file:
        if not os.path.exists(args.rsa_file):
            raise SystemExit(
                f"{args.rsa_file} does not exist. Produce it where the structures are:\n"
                "    python extract_rsa.py --pdb_dir <structures> --out rsa_per_residue.csv"
            )
        rsa_values = hotspot_rsa_from_file(data, args.rsa_file, args.rsa_match)
    else:
        cache_file = None if args.no_cache else os.path.join(out_dir, "hotspot_rsa_cache.npy")
        rsa_values = hotspot_rsa(data, args.pdb_dir, args.pdb_pattern, cache_file)
        if not rsa_values:
            print("   ➡️  No structures here? Run src/extract_rsa.py where they are and "
                  "pass the CSV with --rsa_file.")

    correlation, p_value = make_figure(data, class_df, rsa_values, out_dir,
                                       args.stem, args.paper_ylim, args.dpi,
                                       combined_only=args.figure_only)

    # -------------------------------
    # Numbers quoted in the text
    # -------------------------------
    exposed = (float(np.mean(np.array(rsa_values) > EXPOSURE_CUTOFF)) if rsa_values else None)
    summary = {
        "dataset": dataset_label,
        "n_proteins": int(len(data)),
        "threshold": CUTOFF,
        "pearson_r_density": float(correlation),
        "pearson_p_density": float(p_value),
        "median_per_protein_f1": float(data["f1_score"].median()),
        "median_per_protein_mcc": float(data["mcc"].median()),
        "fraction_proteins_f1_above_0.5": float((data["f1_score"] > 0.5).mean()),
        "fraction_proteins_mcc_above_0.5": float((data["mcc"] > 0.5).mean()),
        "n_rsa_values": len(rsa_values),
        "fraction_predicted_above_exposure_cutoff": exposed,
        "mean_log_odds_by_class": {
            row["Feature"]: (None if pd.isna(row["mean"]) else float(row["mean"]))
            for _, row in class_df.iterrows()
        },
    }
    if not args.figure_only:
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    print("\n" + "=" * 62)
    print(f"Proteins                      {summary['n_proteins']}")
    print(f"Pearson r (density)           {correlation:.4f}  (p = {p_value:.3e})")
    print(f"Median per-protein F1 / MCC   {summary['median_per_protein_f1']:.3f} / "
          f"{summary['median_per_protein_mcc']:.3f}")
    print(f"Proteins with F1 > 0.5        {100 * summary['fraction_proteins_f1_above_0.5']:.1f}%")
    print(f"Proteins with MCC > 0.5       {100 * summary['fraction_proteins_mcc_above_0.5']:.1f}%")
    if exposed is not None:
        print(f"Predicted residues RSA > {EXPOSURE_CUTOFF}  "
              f"{100 * exposed:.1f}%  (n = {len(rsa_values)})")
    print("Mean log-odds ratio by class:")
    for _, row in class_df.iterrows():
        value = "n/a" if pd.isna(row["mean"]) else f"{row['mean']:.3f}"
        print(f"   {row['Feature']:<13} {value}")
    print("=" * 62)
    print(f"\n Everything written to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
