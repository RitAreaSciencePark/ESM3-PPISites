#!/usr/bin/env python3
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_THRESHOLD = 0.7
PROB_SEP = ";"
PROB_DECIMALS = 4


ID_COLUMN_CANDIDATES = [
    "uniprot_id", "uniprot", "protein_id", "pdb_id", "chain_id", "id", "name",
    "accession", "entry", "identifier",
]


def protein_ids_from_sequences(sequences: Sequence[str], id_list: Optional[Sequence]) -> List[str]:
    """Check the protein ids (one per sequence, non-empty, unique) and return them as text."""
    if id_list is None:
        raise SystemExit(
            "No protein identifiers were given. Pass --id_column naming the column of "
            "the test CSV that holds them (see read_id_column for the names tried "
            "automatically)."
        )
    if len(id_list) != len(sequences):
        raise SystemExit(
            f"{len(id_list)} identifiers for {len(sequences)} sequences. The id column "
            "must have one row per protein, in the same order as the sequences."
        )
    ids = [str(x).strip() for x in id_list]

    blank = [i for i, x in enumerate(ids) if not x or x.lower() == "nan"]
    if blank:
        raise SystemExit(
            f"{len(blank)} protein(s) have an empty identifier, first at row {blank[0]}."
        )
    duplicates = {x for x in ids if ids.count(x) > 1} if len(set(ids)) != len(ids) else set()
    if duplicates:
        example = ", ".join(sorted(duplicates)[:5])
        raise SystemExit(
            f"{len(duplicates)} identifier(s) appear more than once (e.g. {example}). "
            "Protein ids must be unique: they key the per-protein analysis and the "
            "protein-level bootstrap."
        )
    return ids


def read_id_column(csv_path: str, id_column: Optional[str], n_expected: int) -> list:
    """Read the protein ids of a test CSV, from id_column or from a known column name."""
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Could not read {csv_path} to get the protein ids: {exc}")

    if len(df) != n_expected:
        raise SystemExit(
            f"{csv_path} has {len(df)} rows but {n_expected} proteins were loaded from it. "
            "The id column cannot be lined up with the sequences."
        )

    if id_column:
        if id_column not in df.columns:
            raise SystemExit(
                f"Column {id_column!r} is not in {csv_path}. Columns present: "
                f"{', '.join(map(str, df.columns))}"
            )
        return df[id_column].tolist()

    for candidate in ID_COLUMN_CANDIDATES:
        for column in df.columns:
            if str(column).strip().lower() == candidate:
                print(f"✅ Protein ids from column {column!r} of {os.path.basename(csv_path)}",
                      flush=True)
                return df[column].tolist()

    raise SystemExit(
        f"No protein id column found in {csv_path}. Columns present: "
        f"{', '.join(map(str, df.columns))}\n"
        f"Pass --id_column <name> to say which one holds the identifiers."
    )


# -------------------------------
# Per-residue dump
# -------------------------------
def save_residue_predictions(logits: np.ndarray, labels: np.ndarray, protein_ids: Sequence[str],
                             out_path: str, write_labels: bool = True,
                             sequences: Optional[Sequence[str]] = None,
                             threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Write one row per residue (probability and call at the threshold) and return the table."""
    logits = np.asarray(logits)
    if logits.ndim == 3 and logits.shape[-1] == 1:
        logits = logits[..., 0]
    labels = np.asarray(labels)

    if logits.shape != labels.shape:
        raise ValueError(
            f"logits shape {logits.shape} does not match labels shape {labels.shape}"
        )
    if len(protein_ids) != labels.shape[0]:
        raise ValueError(
            f"{len(protein_ids)} protein ids for {labels.shape[0]} predicted proteins"
        )

    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))

    rows_pid, rows_seq, rows_res, rows_lab, rows_prob, rows_aa = [], [], [], [], [], []
    for i in range(labels.shape[0]):
        valid = labels[i] != -100
        n_valid = int(valid.sum())
        if n_valid == 0:
            print(f"⚠️  protein {protein_ids[i]} has no valid residue in the predictions.",
                  flush=True)
            continue
        rows_pid.append(np.repeat(protein_ids[i], n_valid))
        rows_seq.append(np.repeat(i, n_valid))
        rows_res.append(np.arange(n_valid))
        rows_lab.append(labels[i][valid].astype(int))
        rows_prob.append(probs[i][valid])
        if sequences is not None:
            rows_aa.append(residue_letters(sequences[i], n_valid, protein_ids[i]))

    columns = {
        "protein_id": np.concatenate(rows_pid),
        "seq_index": np.concatenate(rows_seq),
        "residue_index": np.concatenate(rows_res),
    }
    if sequences is not None:
        columns["residue"] = np.concatenate(rows_aa)
    if write_labels:
        columns["label"] = np.concatenate(rows_lab)
    columns["prob"] = np.concatenate(rows_prob)
    df = pd.DataFrame(columns)
    df["prediction"] = (df["prob"] > threshold).astype(int)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(
        f"Saved {len(df)} residue predictions over {df['protein_id'].nunique()} proteins "
        f"to {out_path} (prediction = prob > {threshold})",
        flush=True,
    )
    return df


def residue_letters(sequence: str, n_expected: int, protein_id: str) -> np.ndarray:
    """The amino acids of one protein, as an array of single characters."""
    letters = list(sequence)
    if len(letters) != n_expected:
        raise ValueError(
            f"protein {protein_id}: the sequence has {len(letters)} residues but "
            f"{n_expected} were predicted."
        )
    return np.asarray(letters, dtype=object)


def save_residue_probabilities(prob_arrays: Sequence[np.ndarray], protein_ids: Sequence[str],
                               out_path: str, label_arrays: Optional[Sequence] = None,
                               sequences: Optional[Sequence[str]] = None,
                               threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Write one row per residue from probability arrays and return the table."""
    if len(prob_arrays) != len(protein_ids):
        raise ValueError(
            f"{len(protein_ids)} protein ids for {len(prob_arrays)} predicted proteins"
        )

    rows_pid, rows_seq, rows_res, rows_prob, rows_lab, rows_aa = [], [], [], [], [], []
    for i, (protein_id, probs) in enumerate(zip(protein_ids, prob_arrays)):
        probs = np.asarray(probs, dtype=float)
        n = len(probs)
        if n == 0:
            print(f"⚠️  protein {protein_id} has no predicted residue.", flush=True)
            continue
        rows_pid.append(np.repeat(protein_id, n))
        rows_seq.append(np.repeat(i, n))
        rows_res.append(np.arange(n))
        rows_prob.append(probs)
        if sequences is not None:
            rows_aa.append(residue_letters(sequences[i], n, protein_id))
        if label_arrays is not None:
            labels = np.asarray(label_arrays[i]).astype(int)
            if len(labels) != n:
                raise ValueError(
                    f"protein {protein_id}: {len(labels)} labels for {n} probabilities"
                )
            rows_lab.append(labels)

    columns = {
        "protein_id": np.concatenate(rows_pid),
        "seq_index": np.concatenate(rows_seq),
        "residue_index": np.concatenate(rows_res),
    }
    if sequences is not None:
        columns["residue"] = np.concatenate(rows_aa)
    if label_arrays is not None:
        columns["label"] = np.concatenate(rows_lab)
    columns["prob"] = np.concatenate(rows_prob)
    df = pd.DataFrame(columns)
    df["prediction"] = (df["prob"] > threshold).astype(int)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(
        f"Saved {len(df)} residue predictions over {df['protein_id'].nunique()} proteins "
        f"to {out_path} (prediction = prob > {threshold})",
        flush=True,
    )
    return df


# -------------------------------
# One row per chain, in the AlphaFold3 shape
# -------------------------------
CHAIN_COLUMNS = {"pdb_id", "chain", "sequence", "prediction"}
RESIDUE_COLUMNS = {"protein_id", "residue_index", "prob"}


def prediction_shape(df: pd.DataFrame) -> Optional[str]:
    """
    Which of the two shapes a prediction table is, by its columns:

      "residues"  one row per residue: protein_id, residue_index, ..., prob
      "chains"    one row per chain:   pdb_id, chain, sequence, prediction

    Returns None when it is neither.
    """
    columns = set(df.columns)
    if RESIDUE_COLUMNS <= columns:
        return "residues"
    if CHAIN_COLUMNS <= columns:
        return "chains"
    return None


def format_prob_string(probs: Sequence[float], decimals: int = PROB_DECIMALS) -> str:
    """Per-residue probabilities as one ';'-separated string, one per residue."""
    return PROB_SEP.join(f"{float(p):.{decimals}f}" for p in np.asarray(probs, dtype=float))


def parse_prob_string(text: str, where: str = "prediction") -> np.ndarray:
    """Inverse of format_prob_string. Returns a float array."""
    parts = [piece for piece in str(text).strip().split(PROB_SEP) if piece != ""]
    try:
        return np.asarray([float(piece) for piece in parts], dtype=float)
    except ValueError as problem:
        raise ValueError(f"{where}: not a list of probabilities ({problem})")


def split_protein_id(protein_id: str) -> Tuple[str, str]:
    """7SO5_H -> ("7SO5", "H"). An id with no underscore keeps an empty chain."""
    text = str(protein_id)
    if "_" in text:
        pdb_id, chain = text.rsplit("_", 1)
        return pdb_id, chain
    return text, ""


def save_chain_predictions(prob_arrays: Sequence[np.ndarray], protein_ids: Sequence[str],
                           sequences: Sequence[str], out_path: str,
                           threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Write one row per chain, in the AlphaFold3 shape, and return the table."""
    rows = []
    for protein_id, probs, sequence in zip(protein_ids, prob_arrays, sequences):
        probs = np.asarray(probs, dtype=float)
        sequence = "".join(str(sequence).split())
        if len(probs) != len(sequence):
            raise ValueError(
                f"protein {protein_id}: {len(probs)} probabilities for "
                f"{len(sequence)} residues."
            )
        pdb_id, chain = split_protein_id(protein_id)
        rows.append({
            "pdb_id": pdb_id,
            "chain": chain,
            "sequence": sequence,
            "prediction": "".join("1" if p > threshold else "0" for p in probs),
            "prob": format_prob_string(probs),
            "merged_from": str(protein_id),
        })

    df = pd.DataFrame(rows, columns=["pdb_id", "chain", "sequence", "prediction",
                                     "prob", "merged_from"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(
        f"✅ Saved {len(df)} chains to {out_path} "
        f"(one row per chain, prediction = prob > {threshold}; the per-residue "
        f"probabilities are kept in 'prob', so another cutoff needs no re-run)",
        flush=True,
    )
    return df
