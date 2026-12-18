#!/usr/bin/env python3
"""Remove the proteins of a split that have a similar hit in a partner set.

The hit tables are produced beforehand (MMseqs2 for sequences, Foldseek
for structures) and are never modified.  The steps are applied in the
order given: first all sequence hit tables, then all structure hit
tables.  Each removed protein is attributed to the first step that flags
it and written, with its tool and partner, to the removed-ids table.
"""
import argparse
import csv
from pathlib import Path

import pandas as pd
from run_info import announce

SEQUENCE_COLUMNS = ["query", "target", "identity", "alignment_length",
                    "e_value", "bit_score"]
STRUCTURE_COLUMNS = ["query", "target", "aligned_tm", "query_tm",
                     "target_tm", "e_value"]
STRUCTURE_SUFFIX = "_esm3"


def read_hits(path: Path, columns: list) -> pd.DataFrame:
    """Read a tab separated hit table (an empty file gives no hits)."""
    try:
        hits = pd.read_csv(path, sep="\t", names=columns)
    except pd.errors.EmptyDataError:
        hits = pd.DataFrame(columns=columns)
    hits["query"] = hits["query"].astype(str).str.replace(
        STRUCTURE_SUFFIX, "", regex=False)
    return hits


def sequence_hit_ids(hits: pd.DataFrame, min_identity: float,
                     max_e_value: float) -> set:
    """Return the query ids with a significant, similar sequence hit."""
    similar = (hits["identity"] > min_identity) & (
        hits["e_value"] < max_e_value)
    return set(hits.loc[similar, "query"])


def structure_hit_ids(hits: pd.DataFrame, min_tm_score: float,
                      max_e_value: float) -> set:
    """Return the query ids with a significant, similar structure hit.

    The TM-score is normalized by the query or by the target length.
    """
    similar = (hits["e_value"] < max_e_value) & (
        (hits["query_tm"] > min_tm_score)
        | (hits["target_tm"] > min_tm_score))
    return set(hits.loc[similar, "query"])


def parse_labeled_paths(items: list) -> list:
    """Split LABEL=PATH items into (label, Path) pairs."""
    pairs = []
    for item in items or []:
        label, path = item.split("=", 1)
        pairs.append((label, Path(path)))
    return pairs


def build_steps(args: argparse.Namespace) -> list:
    """Return the ordered (tool, partner, flagged ids) filtering steps."""
    steps = []
    for label, path in parse_labeled_paths(args.sequence_hits):
        hits = read_hits(path, SEQUENCE_COLUMNS)
        steps.append(("mmseqs", label, sequence_hit_ids(
            hits, args.min_seq_identity, args.max_evalue)))
    for label, path in parse_labeled_paths(args.structure_hits):
        hits = read_hits(path, STRUCTURE_COLUMNS)
        steps.append(("foldseek", label, structure_hit_ids(
            hits, args.min_tm_score, args.max_evalue)))
    return steps


def main() -> None:
    """Filter the split and write the final csv and the removed-ids table."""
    announce("filter_hits.py")
    args = build_parser().parse_args()
    with open(args.input_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)
    id_column = columns[0]
    remaining = {row[id_column] for row in rows}
    removed_rows = []
    for tool, partner, flagged in build_steps(args):
        newly_removed = flagged & remaining
        remaining -= newly_removed
        removed_rows += [(protein, tool, partner)
                         for protein in sorted(newly_removed)]
        print(f"{args.input_csv.name}: {tool} vs {partner}: "
              f"removed {len(newly_removed)}, {len(remaining)} left")
    with open(args.output_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(row for row in rows if row[id_column] in remaining)
    pd.DataFrame(removed_rows, columns=["id", "tool", "partner"]).to_csv(
        args.removed_tsv, sep="\t", index=False)


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--removed-tsv", type=Path, required=True)
    parser.add_argument("--sequence-hits", nargs="+", metavar="LABEL=PATH",
                        help="MMseqs2 hit tables, one per partner set")
    parser.add_argument("--structure-hits", nargs="+", metavar="LABEL=PATH",
                        help="Foldseek hit tables, one per partner set")
    parser.add_argument("--min-seq-identity", type=float, required=True)
    parser.add_argument("--min-tm-score", type=float, required=True)
    parser.add_argument("--max-evalue", type=float, required=True)
    return parser


if __name__ == "__main__":
    main()
