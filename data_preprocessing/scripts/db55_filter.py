#!/usr/bin/env python3
"""Discard the DB5.5 cases with a sequence or structure hit in the filtered training sets.

The chains of every case (bound complex and both unbound structures, listed in
case_chains.tsv) were searched against the training sets with MMseqs2 (reference sequences) and
Foldseek (structures). The MMseqs2 table already holds only the hits above the identity
threshold; a Foldseek hit needs an E-value below the maximum and a TM-score above the minimum,
normalized by the query or the target (thresholds of pipeline.json). Only targets that survived
the filtering of the training set count. A case with at least one hit of any of its chains in
any training set is discarded and flagged in the removed table.
"""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from run_info import announce

FOLDSEEK_COLUMNS = ["query", "target", "aligned_tm", "query_tm", "target_tm", "e_value"]
MMSEQS_COLUMNS = ["query", "target", "identity"]
STRUCTURE_SUFFIX = "_esm3"
REMOVED_COLUMNS = ["complex", "chain", "train_set", "tool", "target", "identity", "query_tm",
                   "target_tm", "e_value"]


def read_table(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read the first columns of a tab separated hit table (an empty file gives no hits)."""
    try:
        hits = pd.read_csv(path, sep="\t", header=None, names=columns, usecols=range(len(columns)))
    except pd.errors.EmptyDataError:
        hits = pd.DataFrame(columns=columns)
    hits["query"] = hits["query"].astype(str).str.removesuffix(".pdb")
    hits["target"] = hits["target"].astype(str).str.removesuffix(STRUCTURE_SUFFIX)
    return hits


def read_significant_hits(foldseek_path: Path, mmseqs_path: Path, kept_targets: set[str],
                          max_e_value: float, min_tm_score: float) -> pd.DataFrame:
    """Return the significant hits of both tools against the kept training proteins.

    Args:
        foldseek_path: Foldseek hit table of the chains (tab separated, FOLDSEEK_COLUMNS).
        mmseqs_path: MMseqs2 hit table of the chains (tab separated, identity in column 3).
        kept_targets: Ids of the proteins of the filtered training set.
        max_e_value: A Foldseek hit needs an E-value below this value.
        min_tm_score: A Foldseek hit needs a query or target TM-score above this value.

    Returns:
        The hits (query = chain, target = training protein), with a tool column.
    """
    structure = read_table(foldseek_path, FOLDSEEK_COLUMNS)
    structure = structure[(structure["e_value"] < max_e_value) & (
        (structure["query_tm"] > min_tm_score) | (structure["target_tm"] > min_tm_score))]
    sequence = read_table(mmseqs_path, MMSEQS_COLUMNS)
    hits = pd.concat([structure.assign(tool="foldseek"), sequence.assign(tool="mmseqs")],
                     ignore_index=True)
    return hits[hits["target"].isin(kept_targets)]


def main() -> None:
    """Write the cases without hits and the removed cases with their hits."""
    announce("db55_filter.py")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True, help="DB5.5 heterodimer TSV")
    parser.add_argument("--case-chains", type=Path, required=True, help="case_chains.tsv")
    parser.add_argument("--config", type=Path, required=True, help="pipeline.json")
    parser.add_argument("--train", nargs=4, action="append", required=True,
                        metavar=("NAME", "FOLDSEEK_M8", "MMSEQS_M8", "FILTERED_TRAIN_CSV"),
                        help="training set: name, hits of the chains, filtered csv")
    parser.add_argument("--output", type=Path, required=True, help="TSV of the kept cases")
    parser.add_argument("--removed-output", type=Path, required=True, help="TSV of the hits")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    found = []
    for name, foldseek_path, mmseqs_path, train_csv in args.train:
        kept_targets = set(pd.read_csv(train_csv, usecols=["uniprot_id"])["uniprot_id"].astype(str))
        hits = read_significant_hits(Path(foldseek_path), Path(mmseqs_path), kept_targets,
                                     config["max_evalue"], config["min_tm_score"])
        found.append(hits.assign(train_set=name))
    hits = pd.concat(found, ignore_index=True)

    with open(args.case_chains, newline="") as handle:
        chain_files = {row["complex"]: {f.removesuffix(".pdb") for f in row["chain_files"].split()}
                       for row in csv.DictReader(handle, delimiter="\t")}
    flagged, discarded = [], set()
    for case, chains in chain_files.items():
        for hit in hits[hits["query"].isin(chains)].to_dict("records"):
            discarded.add(case)
            flagged.append({"complex": case, "chain": hit["query"], **hit})

    table = pd.read_csv(args.table, sep="\t")
    table[table["complex"].isin(chain_files) & ~table["complex"].isin(discarded)].to_csv(
        args.output, sep="\t", index=False)
    pd.DataFrame(flagged, columns=REMOVED_COLUMNS).to_csv(
        args.removed_output, sep="\t", index=False)
    print(f"{len(table)} cases: {len(chain_files)} with extracted chains, "
          f"{len(discarded)} discarded for hits, "
          f"{len(chain_files) - len(discarded)} kept -> {args.output}")


if __name__ == "__main__":
    main()
