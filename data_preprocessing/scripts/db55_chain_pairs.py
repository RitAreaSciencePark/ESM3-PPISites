#!/usr/bin/env python3
"""Pair the bound and unbound chains of the DB5.5 cases and record whether their references differ.

In every kept case the receptor chains of the bound complex (before the colon of `complex`)
correspond to the chains of `pdb1`, and the ligand chains (after the colon) to those of `pdb2`.
Chains of multi-chain sides (e.g. AB with LH) are paired by the best match of their reference
sequences (mmCIF SEQRES, from chain_alignment.tsv). For each pair the table records whether the
two reference sequences are identical and how similar they are.
"""
import argparse
import csv
from pathlib import Path

from Bio import Align

from db55_structures import parse_reference
from run_info import announce

COLUMNS = ["complex", "side", "bound_chain", "unbound_chain", "bound_reference_length",
           "unbound_reference_length", "same_reference", "reference_identity"]


def make_aligner() -> Align.PairwiseAligner:
    """Return a local aligner with match 1, mismatch -1 and affine gap penalties."""
    return Align.PairwiseAligner(mode="local", match_score=1, mismatch_score=-1,
                                 open_gap_score=-2, extend_gap_score=-1)


def similarity(aligner: Align.PairwiseAligner, first: str, second: str) -> float:
    """Return the local alignment score divided by the length of the shorter sequence."""
    return aligner.score(first, second) / max(1, min(len(first), len(second)))


def read_references(path: Path) -> dict[tuple[str, str], str]:
    """Return the reference sequence of each (pdb_id, chain_id) of chain_alignment.tsv."""
    with open(path, newline="") as handle:
        return {(row["pdb"], row["chain"]): row["reference_sequence"]
                for row in csv.DictReader(handle, delimiter="\t")}


def chains_of(pdb_id: str, chains: list[str], references: dict) -> list[str]:
    """Return the chains of a reference, or all chains of the entry when the table gives none."""
    return chains or sorted(chain for pdb, chain in references if pdb == pdb_id)


def pair_side(aligner: Align.PairwiseAligner, bound: list[tuple[str, str]],
              unbound: list[tuple[str, str]], references: dict) -> list[tuple]:
    """Pair bound with unbound chains greedily by decreasing reference similarity."""
    scored = sorted(((similarity(aligner, references[b], references[u]), b, u)
                     for b in bound for u in unbound), reverse=True)
    pairs, used_bound, used_unbound = [], set(), set()
    for score, b, u in scored:
        if b not in used_bound and u not in used_unbound:
            pairs.append((b, u, score))
            used_bound.add(b)
            used_unbound.add(u)
    return pairs


def main() -> None:
    """Write the chain pairs of the kept cases."""
    announce("db55_chain_pairs.py")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True, help="DB5.5 heterodimer TSV")
    parser.add_argument("--case-chains", type=Path, required=True, help="case_chains.tsv")
    parser.add_argument("--alignment", type=Path, required=True, help="chain_alignment.tsv")
    parser.add_argument("--output", type=Path, required=True, help="chain_pairs.tsv")
    args = parser.parse_args()

    references = read_references(args.alignment)
    with open(args.case_chains, newline="") as handle:
        kept = {row["complex"] for row in csv.DictReader(handle, delimiter="\t")}
    aligner = make_aligner()
    rows = []
    with open(args.table, newline="") as handle:
        for case in csv.DictReader(handle, delimiter="\t"):
            if case["complex"] not in kept:
                continue
            receptor, ligand = case["complex"].replace("*", "").strip().split(":")
            bound_pdb, receptor_chains = parse_reference(receptor)
            sides = (("receptor", [(bound_pdb, c) for c in receptor_chains], case["pdb1"]),
                     ("ligand", [(bound_pdb, c) for c in ligand.strip()], case["pdb2"]))
            for side, bound, unbound_reference in sides:
                unbound_pdb, unbound_chains = parse_reference(unbound_reference)
                unbound = [(unbound_pdb, c) for c in chains_of(unbound_pdb, unbound_chains,
                                                               references)]
                for b, u, score in pair_side(aligner, bound, unbound, references):
                    rows.append([case["complex"], side, f"{b[0]}_{b[1]}", f"{u[0]}_{u[1]}",
                                 len(references[b]), len(references[u]),
                                 references[b] == references[u], round(score, 3)])
    with open(args.output, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    different = sum(1 for row in rows if not row[6])
    print(f"{len(rows)} chain pairs, {different} with different references -> {args.output}")


if __name__ == "__main__":
    main()
