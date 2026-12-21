#!/usr/bin/env python3
"""Filter the train and validation splits of one dataset with the hit tables.

The hit tables are produced beforehand (MMseqs2 for sequences, Foldseek
for structures) and are never modified.  Both splits lose the proteins
similar to the external benchmark.  The train and validation splits must
also be dissimilar to each other: the proteins are removed from the
validation split, from the training split or from the cheaper one
(--remove-from).  Only train proteins that survive the benchmark filter
count as partners.  Each removed protein is attributed to the first step
that flags it (sequence steps first, then structure steps) and written,
with its tool and partner, to the removed-ids table of its split.
"""
import argparse
import csv
from pathlib import Path

import pandas as pd

from run_info import announce

SEQUENCE_COLUMNS = ["query", "target"]   # first columns of the matches table
STRUCTURE_COLUMNS = ["query", "target", "aligned_tm", "query_tm",
                     "target_tm", "e_value"]
STRUCTURE_SUFFIX = "_esm3"
TEST_LABEL = "ZK448"
CHOICES = ["validation", "training", "cheapest"]


def read_hits(path: Path, columns: list) -> pd.DataFrame:
    """Read a tab separated hit table (an empty file gives no hits)."""
    try:
        hits = pd.read_csv(path, sep="\t", header=None, names=columns,
                           usecols=range(len(columns)))
    except pd.errors.EmptyDataError:
        hits = pd.DataFrame(columns=columns)
    for column in ("query", "target"):
        hits[column] = hits[column].astype(str).str.replace(
            STRUCTURE_SUFFIX, "", regex=False)
    return hits


def read_pairs(sequence_path: Path, structure_path: Path,
               min_tm_score: float, max_e_value: float) -> dict:
    """Return the (query, target) pairs of the significant hits per tool.

    The MMseqs2 table already holds only the hits above the identity
    threshold.  A Foldseek hit needs an E-value below the maximum and a
    TM-score above the minimum, normalized by the query or the target.
    """
    sequence = read_hits(sequence_path, SEQUENCE_COLUMNS)
    structure = read_hits(structure_path, STRUCTURE_COLUMNS)
    similar = (structure["e_value"] < max_e_value) & (
        (structure["query_tm"] > min_tm_score)
        | (structure["target_tm"] > min_tm_score))
    structure = structure[similar]
    return {"mmseqs": set(zip(sequence["query"], sequence["target"])),
            "foldseek": set(zip(structure["query"], structure["target"]))}


def queries(pairs: set) -> set:
    """Return the query ids of a set of (query, target) pairs."""
    return {query for query, _ in pairs}


def targets(pairs: set) -> set:
    """Return the target ids of a set of (query, target) pairs."""
    return {target for _, target in pairs}


def read_split(path: Path) -> tuple:
    """Return the column names and the rows of a split csv."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def apply_steps(columns: list, rows: list, steps: list) -> tuple:
    """Apply the (tool, partner, flagged ids) steps in order.

    Returns:
        The kept rows and the (id, tool, partner) of the removed proteins.
    """
    remaining = {row[columns[0]] for row in rows}
    removed = []
    for tool, partner, flagged in steps:
        newly_removed = flagged & remaining
        remaining -= newly_removed
        removed += [(protein, tool, partner)
                    for protein in sorted(newly_removed)]
        print(f"  {tool} vs {partner}: removed {len(newly_removed)}, "
              f"{len(remaining)} left")
    return [row for row in rows if row[columns[0]] in remaining], removed


def write_split(columns: list, rows: list, removed: list, csv_path: Path,
                removed_path: Path) -> None:
    """Write the final csv and the removed-ids table of a split."""
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    pd.DataFrame(removed, columns=["id", "tool", "partner"]).to_csv(
        removed_path, sep="\t", index=False)


def choose_side(remove_from: str, validation_cost: int,
                training_cost: int) -> str:
    """Return 'validation' or 'training': the split that loses proteins."""
    if remove_from == "cheapest":
        return "validation" if validation_cost <= training_cost \
            else "training"
    return remove_from


def main() -> None:
    """Filter both splits and write the final csv and removed tables."""
    announce("filter_hits.py")
    args = build_parser().parse_args()
    train_columns, train_rows = read_split(args.train_csv)
    val_columns, val_rows = read_split(args.val_csv)
    train_ids = {row[train_columns[0]] for row in train_rows}
    val_ids = {row[val_columns[0]] for row in val_rows}
    thresholds = (args.min_tm_score, args.max_evalue)
    train_test = read_pairs(args.train_test_mmseqs, args.train_test_foldseek,
                            *thresholds)
    val_test = read_pairs(args.val_test_mmseqs, args.val_test_foldseek,
                          *thresholds)
    overlap = read_pairs(args.val_train_mmseqs, args.val_train_foldseek,
                         *thresholds)
    train_left = train_ids - queries(train_test["mmseqs"]) \
        - queries(train_test["foldseek"])
    val_left = val_ids - queries(val_test["mmseqs"]) \
        - queries(val_test["foldseek"])
    overlap = {tool: {(query, target) for query, target in pairs
                      if target in train_left}
               for tool, pairs in overlap.items()}
    alive = {tool: {(query, target) for query, target in pairs
                    if query in val_left}
             for tool, pairs in overlap.items()}
    validation_cost = len(queries(alive["mmseqs"] | alive["foldseek"]))
    training_cost = len(targets(alive["mmseqs"] | alive["foldseek"]))
    side = choose_side(args.remove_from, validation_cost, training_cost)
    print(f"{args.val_csv.stem}: remove-from {args.remove_from}; cost "
          f"validation {validation_cost}, training {training_cost} -> "
          f"remove from {side}")
    train_steps = [(tool, TEST_LABEL, queries(train_test[tool]))
                   for tool in ("mmseqs", "foldseek")]
    val_steps = [(tool, TEST_LABEL, queries(val_test[tool]))
                 for tool in ("mmseqs", "foldseek")]
    if side == "validation":
        val_steps = [("mmseqs", "train", queries(overlap["mmseqs"])),
                     val_steps[0],
                     ("foldseek", "train", queries(overlap["foldseek"])),
                     val_steps[1]]
    else:
        train_steps = [train_steps[0],
                       ("mmseqs", "validation", targets(alive["mmseqs"])),
                       train_steps[1],
                       ("foldseek", "validation", targets(alive["foldseek"]))]
    print(f"{args.train_csv.stem}:")
    train_rows, train_removed = apply_steps(train_columns, train_rows,
                                            train_steps)
    print(f"{args.val_csv.stem}:")
    val_rows, val_removed = apply_steps(val_columns, val_rows, val_steps)
    write_split(train_columns, train_rows, train_removed,
                args.train_output_csv, args.train_removed_tsv)
    write_split(val_columns, val_rows, val_removed, args.val_output_csv,
                args.val_removed_tsv)


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("train", "val"):
        parser.add_argument(f"--{name}-csv", type=Path, required=True)
        parser.add_argument(f"--{name}-output-csv", type=Path, required=True)
        parser.add_argument(f"--{name}-removed-tsv", type=Path,
                            required=True)
    for pair in ("train-test", "val-test", "val-train"):
        for tool in ("mmseqs", "foldseek"):
            parser.add_argument(f"--{pair}-{tool}", type=Path, required=True,
                                metavar="M8", help=f"{tool} hits {pair}")
    parser.add_argument("--remove-from", choices=CHOICES, required=True,
                        help="split that loses the train-validation hits")
    parser.add_argument("--min-tm-score", type=float, required=True)
    parser.add_argument("--max-evalue", type=float, required=True)
    return parser


if __name__ == "__main__":
    main()
