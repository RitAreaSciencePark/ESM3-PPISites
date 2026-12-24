#!/usr/bin/env python3

import argparse
import glob
import importlib
import json
import os
import pickle
import sys
from types import ModuleType
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_MODEL_NAME = "EvolutionaryScale/esm3-sm-open-v1"

# Column names searched, in order, when --id_column is not given.
ID_COLUMN_CANDIDATES = [
    "uniprot_id", "uniprot", "protein_id", "pdb_id", "chain_id", "id", "name",
    "accession", "entry", "identifier",
]
LABEL_COLUMN_CANDIDATES = ["label", "labels", "interface", "p_interface",
                           "ground_truth", "y"]

HERE = os.path.dirname(os.path.abspath(__file__))
for _root in (os.path.dirname(HERE), HERE, os.getcwd(), os.path.dirname(os.getcwd())):
    if os.path.isdir(os.path.join(_root, "src")) and _root not in sys.path:
        sys.path.insert(0, _root)
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def project_module(name: str, required: bool = True) -> Optional[ModuleType]:
    """Import `src.<name>`, or `<name>`; None when absent and not required."""
    problems = []
    for candidate in (f"src.{name}", name):
        try:
            return importlib.import_module(candidate)
        except ModuleNotFoundError as problem:
            # Only swallow "that module is not here": a dependency genuinely
            # missing inside it must still surface.
            if problem.name not in (candidate, "src"):
                raise
            problems.append(f"{candidate}: {problem}")
    if not required:
        return None
    listings = []
    for root in dict.fromkeys((os.path.dirname(HERE), HERE, os.getcwd())):
        folder = os.path.join(root, "src")
        if os.path.isdir(folder):
            names = sorted(f for f in os.listdir(folder) if f.endswith(".py"))
            listings.append(f"{folder}: " + (", ".join(names) or "(no .py files)"))
    raise SystemExit(
        f"Cannot import {name}.py, which defines the trained model and must match "
        "training. Put it in the src/ directory of this project.\n"
        + ("\n".join(dict.fromkeys(listings)) + "\n" if listings else "")
        + "  " + "\n  ".join(problems)
    )


# -------------------------------
# Input
# -------------------------------
def read_sequences(input_file: str,
                   dataset_type: str) -> Tuple[List[str], Optional[List[List[int]]]]:
    """
    Sequences and per-residue labels from the input CSV.

    Uses the project's own loader when it is importable, so the parsing matches
    training exactly. Otherwise falls back to a plain reader for a `sequence`
    column, with labels as "0101..." or "0,1,0,1" when such a column is there.

    A file with no labels is a legitimate input: labels come back None and the
    output simply has no `label` column.
    """
    data_utils = project_module("data_utils", required=False)
    if data_utils is not None and hasattr(data_utils, "load_biodl_dataset"):
        try:
            return data_utils.load_biodl_dataset(input_file, dataset_type=dataset_type)
        except KeyError as exc:
            print(f"No label column in {os.path.basename(input_file)} ({exc}). "
                  "Predicting without ground truth.")
        except Exception as problem:  # noqa: BLE001
            print(f"load_biodl_dataset could not read {input_file} ({problem}); "
                  "falling back to the plain reader.")
    else:
        print("data_utils.py not importable; reading the input CSV directly.")

    # dtype=str throughout: a label like "0110" is a string of flags, and pandas
    # would otherwise read it as the number 110 and lose the leading zero.
    frame = pd.read_csv(input_file, dtype=str)
    column = next((c for c in frame.columns if str(c).strip().lower() == "sequence"), None)
    if column is None:
        raise SystemExit(
            f"{input_file} has no 'sequence' column. Columns present: "
            + ", ".join(map(str, frame.columns))
        )
    sequences = []
    for raw in frame[column]:
        text = str(raw).strip()
        # Accept both "MKVLA..." and the comma-separated "M,K,V,L,A" form.
        sequences.append("".join(text.split(",")) if "," in text else text)

    label_column = next((c for c in frame.columns
                         if str(c).strip().lower() in LABEL_COLUMN_CANDIDATES), None)
    if label_column is None:
        return sequences, None

    labels = []
    for raw, sequence in zip(frame[label_column], sequences):
        text = str(raw).strip()
        values = [int(float(v)) for v in text.split(",")] if "," in text \
            else [int(c) for c in text if c in "01"]
        if len(values) != len(sequence):
            raise SystemExit(
                f"Column {label_column!r}: {len(values)} labels for a sequence of "
                f"{len(sequence)} residues. Check the label format."
            )
        labels.append(values)
    print(f"Labels from column {label_column!r} of {os.path.basename(input_file)}")
    return sequences, labels


def read_id_column(csv_path: str, id_column: Optional[str], n_expected: int) -> list:
    """The protein identifiers from the input CSV. Never invents one."""
    try:
        frame = pd.read_csv(csv_path)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Could not read {csv_path} to get the protein ids: {exc}")

    if len(frame) != n_expected:
        raise SystemExit(
            f"{csv_path} has {len(frame)} rows but {n_expected} proteins were loaded "
            "from it. The id column cannot be lined up with the sequences."
        )
    if id_column:
        if id_column not in frame.columns:
            raise SystemExit(
                f"Column {id_column!r} is not in {csv_path}. Columns present: "
                + ", ".join(map(str, frame.columns))
            )
        return frame[id_column].tolist()

    for candidate in ID_COLUMN_CANDIDATES:
        for column in frame.columns:
            if str(column).strip().lower() == candidate:
                print(f"Protein ids from column {column!r} of {os.path.basename(csv_path)}")
                return frame[column].tolist()

    raise SystemExit(
        f"No protein id column found in {csv_path}. Columns present: "
        + ", ".join(map(str, frame.columns))
        + "\nPass --id_column <name> to say which one holds the identifiers."
    )


def protein_ids(sequences: Sequence[str], id_list: Sequence) -> List[str]:
    """One identifier per protein: unique, non-empty, in the file's order."""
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
        raise SystemExit(
            f"{len(duplicates)} identifier(s) appear more than once "
            f"(e.g. {', '.join(sorted(duplicates)[:5])}). Protein ids must be unique."
        )
    return ids


# -------------------------------
# Model
# -------------------------------
def model_name_from_run(output_dir: str, dataset: Optional[str], seed: Optional[int],
                        fallback: Optional[str]) -> str:
    """The base model of the run, from the params pickle train_finetuning saved."""
    if fallback:
        return fallback
    exact = os.path.join(output_dir, "results", f"params_dict_{dataset}_seed{seed}.pkl")
    candidates = [exact] if os.path.exists(exact) else sorted(
        glob.glob(os.path.join(output_dir, "results", "params_dict_*.pkl")))
    for path in candidates:
        try:
            with open(path, "rb") as handle:
                saved = pickle.load(handle)
            if saved.get("model_name"):
                print(f"Base model {saved['model_name']!r}, from {os.path.basename(path)}")
                return saved["model_name"]
        except Exception:  # noqa: BLE001
            continue
    print(f"No model_name in the saved runs; using {DEFAULT_MODEL_NAME}. "
          "Pass --model_name if that run used a different base model.")
    return DEFAULT_MODEL_NAME


def build_tokenizer(model_name: str) -> Any:
    """The same tokenizer training used, chosen by the base model's name."""
    if any(x in model_name for x in ["ankh", "T5", "t5"]):
        from transformers import T5Tokenizer
        return T5Tokenizer.from_pretrained(model_name, do_lower_case=False, legacy=True)
    if "esm3" in model_name:
        from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
        return EsmSequenceTokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)


def load_model(model_dir: str, model_name: str) -> Any:
    """The saved checkpoint, on the GPU when there is one, in eval mode."""
    import torch

    ModelForResidueClassification = project_module("models").ModelForResidueClassification

    weights = None
    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = os.path.join(model_dir, name)
        if os.path.exists(candidate):
            weights = candidate
            break
    if weights is None:
        present = ", ".join(sorted(os.listdir(model_dir))) if os.path.isdir(model_dir) else "-"
        raise SystemExit(
            f"No model.safetensors or pytorch_model.bin in {model_dir}. Files there: {present}"
        )

    # pos_weight only ever affected the loss, never the logits.
    model = ModelForResidueClassification(model_name=model_name, pos_weight=[1.0],
                                          num_unfrozen_layers=None)
    if weights.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(weights)
    else:
        state = torch.load(weights, map_location="cpu", weights_only=False)
    if hasattr(state, "state_dict"):
        state = state.state_dict()

    report = model.load_state_dict(state, strict=False)
    if getattr(report, "missing_keys", None):
        print(f"{len(report.missing_keys)} missing key(s) when loading, "
              f"e.g. {report.missing_keys[:3]}")
    if getattr(report, "unexpected_keys", None):
        print(f"{len(report.unexpected_keys)} unexpected key(s), "
              f"e.g. {report.unexpected_keys[:3]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"Weights loaded from {weights} (device: {device})")
    return model


def placeholder_labels(sequences: Sequence[str], tokenizer: Any) -> list:
    """
    The dataset class needs a label per residue to build its tensors. These
    stand in for ground truth that does not exist: they only drive the padding
    mask and are never written out.
    """
    ResidueInterfaceDataset = project_module("dataset_class").ResidueInterfaceDataset
    for build in (lambda seq: [0] * len(seq), lambda seq: "0" * len(seq)):
        labels = [build(seq) for seq in sequences]
        try:
            ResidueInterfaceDataset(sequences, labels, tokenizer)[0]
            return labels
        except Exception:  # noqa: BLE001
            continue
    raise SystemExit(
        "Could not build the dataset without ground-truth labels. Add the label column "
        "to the input CSV."
    )


# -------------------------------
# Full-length coverage
# -------------------------------
def chunk_plan(length: int, window: int, overlap: int) -> List[Tuple[int, int]]:
    """Spans covering [0, length) in windows of `window`, overlapping by `overlap`."""
    if window <= 0:
        raise ValueError("window must be positive")
    if length <= window:
        return [(0, length)]
    overlap = max(0, min(overlap, window - 1))
    step = window - overlap
    spans, start = [], 0
    while True:
        end = min(start + window, length)
        spans.append((max(0, end - window), end))
        if end >= length:
            break
        start += step
    return spans


def stitch(pieces: Sequence[np.ndarray], spans: Sequence[Tuple[int, int]],
           length: int) -> np.ndarray:
    """Average the pieces back into one array of `length`, over the overlaps."""
    total = np.zeros(length, dtype=float)
    count = np.zeros(length, dtype=float)
    for (start, end), piece in zip(spans, pieces):
        piece = np.asarray(piece, dtype=float)
        if len(piece) != end - start:
            raise SystemExit(
                f"A chunk covering residues {start}-{end} came back with {len(piece)} "
                "values. The model truncated inside a chunk; lower --window."
            )
        total[start:end] += piece
        count[start:end] += 1
    if not count.all():
        raise SystemExit(f"{int((count == 0).sum())} residue(s) left uncovered by the chunks.")
    return total / count


def predict_full_length(sequences: Sequence[str], labels: Any,
                        predict_fn: Callable[[Sequence[str], Any], List[np.ndarray]],
                        window: Optional[int] = None,
                        overlap: Optional[int] = None) -> List[np.ndarray]:
    """
    Per-residue probabilities covering every residue of every sequence.

    If the model truncates long sequences, those are predicted again in
    overlapping windows and stitched, so the result always has exactly
    len(sequence) values.
    """
    probs = predict_fn(sequences, labels)
    lengths = [len(seq) for seq in sequences]
    covered = [len(p) for p in probs]

    short = [i for i, (c, n) in enumerate(zip(covered, lengths)) if c < n]
    over = [i for i, (c, n) in enumerate(zip(covered, lengths)) if c > n]
    if over:
        i = over[0]
        raise SystemExit(
            f"Protein {i} came back with {covered[i]} values for {lengths[i]} residues: "
            "more predictions than residues."
        )
    if not short:
        print(f"Every residue predicted: {sum(lengths)} over {len(sequences)} proteins.")
        return probs

    cap = window or max(covered)
    worst = max(lengths[i] - covered[i] for i in short)
    print(f"{len(short)} of {len(sequences)} proteins were truncated by the model at "
          f"{cap} residues (up to {worst} missing). Predicting those in overlapping "
          f"windows of {cap} and stitching.", flush=True)

    step_overlap = cap // 4 if overlap is None else overlap
    for i in short:
        spans = chunk_plan(lengths[i], cap, step_overlap)
        pieces = predict_fn(
            [sequences[i][start:end] for start, end in spans],
            [labels[i][start:end] for start, end in spans],
        )
        probs[i] = stitch(pieces, spans, lengths[i])

    still_short = [i for i, p in enumerate(probs) if len(p) != lengths[i]]
    if still_short:
        raise SystemExit(
            f"{len(still_short)} protein(s) still short after chunking, first is "
            f"{len(probs[still_short[0]])} of {lengths[still_short[0]]} residues."
        )
    print(f"Every residue predicted after chunking: {sum(lengths)} over "
          f"{len(sequences)} proteins.")
    return probs


def probabilities_from_output(logits: np.ndarray, label_ids: np.ndarray) -> List[np.ndarray]:
    """Trainer.predict output -> one probability array per protein, unpadded."""
    logits = np.asarray(logits)
    if logits.ndim == 3 and logits.shape[-1] == 1:
        logits = logits[..., 0]
    label_ids = np.asarray(label_ids)
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    return [probs[i][label_ids[i] != -100] for i in range(label_ids.shape[0])]


# -------------------------------
# Output
# -------------------------------
def complex_of(protein_id: str) -> str:
    """8VYL_A -> 8VYL. An id with no underscore is its own complex (Q9ZC36)."""
    text = str(protein_id)
    return text.rsplit("_", 1)[0] if "_" in text else text


def write_chains(probs: Sequence[np.ndarray], ids: Sequence[str], sequences: Sequence[str],
                 out_path: str, threshold: Optional[float] = None,
                 decimals: int = 2) -> pd.DataFrame:
    """Write one row per chain, with its per-residue probabilities, and return the table."""
    rows = []
    for protein_id, values, sequence in zip(ids, probs, sequences):
        values = np.asarray(values, dtype=float)
        sequence = "".join(str(sequence).split())
        if len(values) != len(sequence):
            raise SystemExit(
                f"protein {protein_id}: {len(values)} probabilities for "
                f"{len(sequence)} residues."
            )
        row = {
            "complex": complex_of(protein_id),
            "id": str(protein_id),
            "sequence": ",".join(sequence),
            "probabilities": " ".join(f"{v:.{decimals}f}" for v in values),
        }
        if threshold is not None:
            row["prediction"] = "".join("1" if v > threshold else "0" for v in values)
        rows.append(row)

    columns = ["complex", "id", "sequence", "probabilities"]
    if threshold is not None:
        columns.append("prediction")
    frame = pd.DataFrame(rows, columns=columns)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"\nWrote {len(frame)} chains to {os.path.abspath(out_path)}")
    print("Columns: " + ", ".join(frame.columns)
          + (f"  (prediction = prob > {threshold}; the probabilities are kept, so "
             "another cutoff needs no re-run)" if threshold is not None
             else "  (probabilities only, no cutoff applied)"))
    return frame


def write_probabilities(probs: Sequence[np.ndarray], ids: Sequence[str], sequences: Sequence[str],
                        out_path: str, labels: Optional[Sequence] = None,
                        threshold: Optional[float] = None) -> pd.DataFrame:
    """One row per residue: ids, the amino acid, the label if any, and prob."""
    rows_pid, rows_seq, rows_res, rows_aa, rows_prob, rows_label = [], [], [], [], [], []
    for index, (protein_id, values, sequence) in enumerate(zip(ids, probs, sequences)):
        values = np.asarray(values, dtype=float)
        sequence = "".join(str(sequence).split())
        if len(values) != len(sequence):
            raise SystemExit(
                f"protein {protein_id}: {len(values)} probabilities for "
                f"{len(sequence)} residues."
            )
        rows_pid.extend([str(protein_id)] * len(values))
        rows_seq.extend([index] * len(values))
        rows_res.extend(range(len(values)))
        rows_aa.extend(list(sequence))
        rows_prob.append(values)
        if labels is not None:
            protein_labels = np.asarray(labels[index], dtype=int)
            if len(protein_labels) != len(values):
                raise SystemExit(
                    f"protein {protein_id}: {len(protein_labels)} labels for "
                    f"{len(values)} residues."
                )
            rows_label.append(protein_labels)

    columns = {
        "protein_id": rows_pid,
        "seq_index": rows_seq,
        "residue_index": rows_res,
        "residue": rows_aa,
    }
    if labels is not None:
        columns["label"] = np.concatenate(rows_label)
    columns["prob"] = np.concatenate(rows_prob)

    frame = pd.DataFrame(columns)
    if threshold is not None:
        frame["prediction"] = (frame["prob"] > threshold).astype(int)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"\nWrote {len(frame)} residues over {frame['protein_id'].nunique()} proteins "
          f"to {os.path.abspath(out_path)}")
    print("Columns: " + ", ".join(frame.columns)
          + (f"  (prediction = prob > {threshold}; prob is kept, so another cutoff "
             "needs no re-run)" if threshold is not None
             else "  (probabilities only, no cutoff applied)"))
    return frame


def main() -> None:
    """Predict per-residue probabilities with the final model and write them."""
    parser = argparse.ArgumentParser(
        description="Forward pass with the final model, per-residue probabilities out"
    )
    parser.add_argument("--input", required=True,
                        help="CSV of sequences to predict on; a label column is used when "
                             "present and not needed otherwise")
    parser.add_argument("--model_dir", default=None,
                        help="The saved model (default <output_dir>/models/final_model)")
    parser.add_argument("--out", default=None,
                        help="Output CSV (default <output_dir>/predictions/"
                             "final_model_predictions_<input name>.csv)")
    parser.add_argument("--output_dir", default="results_finetuning",
                        help="The --output_dir train_finetuning.py wrote into; used for the "
                             "defaults above and to read the base model's name")
    parser.add_argument("--dataset", default=None,
                        help="Training set, used only to find the base model's name")
    parser.add_argument("--seed", type=int, default=None, help="Same purpose as --dataset")
    parser.add_argument("--model_name", default=None,
                        help=f"Base model; read from the saved run when omitted, "
                             f"otherwise {DEFAULT_MODEL_NAME}")
    parser.add_argument("--id_column", default=None,
                        help="Column of the input CSV holding the protein ids; the usual "
                             "names are tried when omitted")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Add the 0/1 'prediction' column, at this cutoff, e.g. "
                             "--threshold 0.7. Left out, no cutoff is applied anywhere "
                             "and the output holds probabilities only.")
    parser.add_argument("--format", default="chains", choices=["chains", "residues"],
                        help="'chains' (default): one row per chain -- complex, id, "
                             "sequence, probabilities, prediction. "
                             "'residues': one row per residue, the CSV shape "
                             "zk_analysis.py and compare_predictions.py read.")
    parser.add_argument("--dataset_type", default="p", help="Passed to load_biodl_dataset")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--window", type=int, default=None,
                        help="Residues per window when a sequence is too long for the model")
    parser.add_argument("--overlap", type=int, default=None,
                        help="Residues shared by consecutive windows; the overlapping "
                             "probabilities are averaged")
    args = parser.parse_args()

    model_dir = args.model_dir or os.path.join(args.output_dir, "models", "final_model")
    if not os.path.isdir(model_dir):
        raise SystemExit(
            f"{model_dir} does not exist. Save one first:\n"
            f"    python select_final_model.py --output_dir {args.output_dir}"
        )
    # The input set's name goes in the output name, so a run on another test
    # set does not overwrite this one. --out still decides when it is given.
    input_stem = os.path.splitext(os.path.basename(args.input))[0]
    out_path = args.out or os.path.join(
        args.output_dir, "predictions", f"final_model_predictions_{input_stem}.csv")

    # Which seed the final model is, when select_final_model.py recorded it.
    seed, dataset = args.seed, args.dataset
    record = os.path.join(model_dir, "selection.json")
    if os.path.exists(record):
        with open(record) as handle:
            saved = json.load(handle)
        seed = seed if seed is not None else saved.get("selected_seed")
        dataset = dataset or saved.get("dataset")
        print(f"{model_dir} is seed {saved.get('selected_seed')}, chosen on "
              f"{saved.get('selected_on')} ({saved.get('selected_on_split')})")

    model_name = model_name_from_run(args.output_dir, dataset, seed, args.model_name)

    sequences, labels = read_sequences(args.input, args.dataset_type)
    ids = protein_ids(sequences, read_id_column(args.input, args.id_column, len(sequences)))
    print(f"{len(sequences)} proteins from {args.input}, ids like {ids[0]}")

    tokenizer = build_tokenizer(model_name)
    has_labels = labels is not None
    model_labels = labels if has_labels else placeholder_labels(sequences, tokenizer)

    model = load_model(model_dir, model_name)

    from transformers import Trainer, TrainingArguments

    ResidueInterfaceDataset = project_module("dataset_class").ResidueInterfaceDataset

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=os.path.join(args.output_dir, "predict_tmp"),
            per_device_eval_batch_size=args.batch_size,
            report_to="none",
        ),
    )

    def predict_fn(batch_sequences: Sequence[str], batch_labels: Any) -> List[np.ndarray]:
        """Return the unpadded per-residue probabilities of a batch of sequences."""
        output = trainer.predict(
            ResidueInterfaceDataset(batch_sequences, batch_labels, tokenizer))
        logits = output.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        return probabilities_from_output(logits, output.label_ids)

    probs = predict_full_length(sequences, model_labels, predict_fn,
                                window=args.window, overlap=args.overlap)

    if args.format == "chains":
        write_chains(probs, ids, sequences, out_path, threshold=args.threshold)
    else:
        write_probabilities(probs, ids, sequences, out_path,
                            labels=labels if has_labels else None,
                            threshold=args.threshold)


if __name__ == "__main__":
    main()
