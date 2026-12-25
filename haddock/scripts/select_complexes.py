#!/usr/bin/env python3
"""Select the DB5.5 complexes to dock: strict heterodimers that pass the leakage filter.

A strict heterodimer has one chain per side in the bound complex (e.g. 1CLV_A:I). A case is
discarded when any chain has a hit of the chosen tools against the chosen training sets
(data_preprocessing/removed_ids/DB5.5_removed.tsv). A Foldseek hit counts when its E-value is
below the maximum and its TM-scores are above the minimum, normalized by the query and the
target (--tm-rule both) or by either of them (--tm-rule either). The kept cases are then
restricted to the chosen difficulties. The output lists, per case, the bound and unbound chain
files of the receptor and the ligand.
"""
import argparse
import json
import re
from pathlib import Path
from typing import List, Set

import pandas as pd

from run_info import announce

STRICT_DIMER = re.compile(r"[0-9A-Z]{4}_[A-Za-z0-9]:[A-Za-z0-9]")
OUTPUT_COLUMNS = ["complex", "difficulty", "category", "irmsd", "dasa", "bound_receptor",
                  "bound_ligand", "unbound_receptor", "unbound_ligand"]


def discarded_complexes(removed: pd.DataFrame, tools: List[str], train_sets: List[str],
                        tm_rule: str, min_tm_score: float, max_evalue: float) -> Set[str]:
    """Return the cases with a significant hit of the tools in the training sets.

    Args:
        removed: The DB5.5_removed.tsv table (one row per hit).
        tools: Tools whose hits count (foldseek, mmseqs).
        train_sets: Training sets whose hits count (BioLiP, PDBbind).
        tm_rule: "both" or "either" TM-score normalizations above the minimum.
        min_tm_score: Minimum TM-score of a Foldseek hit.
        max_evalue: Maximum E-value of a Foldseek hit.
    """
    hits = removed[removed["tool"].isin(tools) & removed["train_set"].isin(train_sets)]
    query_ok = hits["query_tm"] > min_tm_score
    target_ok = hits["target_tm"] > min_tm_score
    similar = (query_ok & target_ok) if tm_rule == "both" else (query_ok | target_ok)
    significant = (hits["tool"] == "mmseqs") | (similar & (hits["e_value"] < max_evalue))
    return set(hits[significant]["complex"])


def select_complexes(table: pd.DataFrame, case_chains: pd.DataFrame, chain_pairs: pd.DataFrame,
                     discarded: Set[str], difficulties: List[str]) -> pd.DataFrame:
    """Return the strict heterodimers without hits and of the chosen difficulties, with chains."""
    pairs = {(str(row.complex), str(row.side)): (str(row.bound_chain), str(row.unbound_chain))
             for row in chain_pairs.itertuples()}
    strict = [case for case in case_chains["complex"]
              if STRICT_DIMER.fullmatch(case) and case not in discarded]
    kept = table[table["complex"].isin(strict) & table["difficulty"].isin(difficulties)].copy()
    for side in ("receptor", "ligand"):
        kept[f"bound_{side}"] = [pairs[(case, side)][0] + ".pdb" for case in kept["complex"]]
        kept[f"unbound_{side}"] = [pairs[(case, side)][1] + ".pdb" for case in kept["complex"]]
    return kept[OUTPUT_COLUMNS].reset_index(drop=True)


def main() -> None:
    """Write the table of the selected complexes."""
    announce("select_complexes.py")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--removed", type=Path, required=True, help="DB5.5_removed.tsv")
    parser.add_argument("--table", type=Path, required=True, help="DB5.5_heterodimers.tsv")
    parser.add_argument("--case-chains", type=Path, required=True, help="case_chains.tsv")
    parser.add_argument("--chain-pairs", type=Path, required=True, help="chain_pairs.tsv")
    parser.add_argument("--preproc-config", type=Path, required=True,
                        help="data_preprocessing pipeline.json (max_evalue, min_tm_score)")
    parser.add_argument("--tools", nargs="+", required=True, help="foldseek and/or mmseqs")
    parser.add_argument("--train-sets", nargs="+", required=True, help="BioLiP and/or PDBbind")
    parser.add_argument("--tm-rule", choices=["both", "either"], required=True)
    parser.add_argument("--difficulties", nargs="+", required=True,
                        help="e.g. Rigid-body, 'Medium Difficulty', Difficult")
    parser.add_argument("--output", type=Path, required=True, help="TSV of the selected cases")
    args = parser.parse_args()

    config = json.loads(args.preproc_config.read_text())
    discarded = discarded_complexes(pd.read_csv(args.removed, sep="\t"), args.tools,
                                    args.train_sets, args.tm_rule, config["min_tm_score"],
                                    config["max_evalue"])
    selected = select_complexes(pd.read_csv(args.table, sep="\t"),
                                pd.read_csv(args.case_chains, sep="\t"),
                                pd.read_csv(args.chain_pairs, sep="\t"), discarded,
                                args.difficulties)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output, sep="\t", index=False)
    print(f"{len(selected)} complexes selected -> {args.output}")


if __name__ == "__main__":
    main()
