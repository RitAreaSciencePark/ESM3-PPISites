#!/usr/bin/env python3
"""Align the observed sequence of every extracted DB5.5 chain to its mmCIF reference sequence.

The reference sequence is the entity sequence of the mmCIF file (SEQRES, canonical letters,
modified residues written as X). The observed sequence is made of the protein residues of the
chain in the first model. Both are aligned globally (the scoring and the mapping of observed to
reference positions are adapted from bio-utils-2). The full alignment is saved once, so that any
quality metric can be computed afterwards without recomputing it:

- chain_alignment.tsv: observed and reference sequences of each chain
- residue_mapping.tsv: reference position (0-based) of each observed residue
- chain_gaps.tsv: coverage of the reference, terminal gaps and internal gaps of each chain
- sequences.fasta: reference sequences of the chains, to be used for the sequence searches
"""
import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from Bio.Align import PairwiseAligner
from Bio.Data.PDBData import protein_letters_3to1_extended
from Bio.PDB import MMCIFParser
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from run_info import announce

PROTEIN_3TO1 = {name.strip().upper(): letter
                for name, letter in protein_letters_3to1_extended.items()}
MATCH_SCORE, MISMATCH_SCORE, GAP_OPEN_SCORE, GAP_EXTEND_SCORE = 2.0, -1.0, -5.0, -0.5
GAP_COLUMNS = ["pdb", "chain", "observed_length", "reference_length", "mapped_residues",
               "coverage", "n_terminal_missing", "c_terminal_missing", "n_internal_gaps",
               "internal_missing", "largest_gap", "gap_sizes"]


def as_list(value: Any) -> list[str]:
    """Return an mmCIF field as a list of strings (single values come as plain strings)."""
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(item) for item in value]


def clean_sequence(sequence: str) -> str:
    """Return an upper-case one-letter sequence, parenthesized residues and non-letters as X."""
    sequence = re.sub(r"\([^)]*\)", "X", sequence)
    return "".join(char if char.isalpha() else "X" for char in "".join(sequence.split()).upper())


def entity_references(cif: dict) -> dict[str, str]:
    """Return the reference sequence of each polymer entity (canonical letters preferred)."""
    canonical = as_list(cif.get("_entity_poly.pdbx_seq_one_letter_code_can"))
    original = as_list(cif.get("_entity_poly.pdbx_seq_one_letter_code"))
    references = {}
    for index, entity_id in enumerate(as_list(cif.get("_entity_poly.entity_id"))):
        raw = canonical[index] if index < len(canonical) else ""
        raw = raw or (original[index] if index < len(original) else "")
        if clean_sequence(raw):
            references[entity_id] = clean_sequence(raw)
    return references


def chain_entities(cif: dict) -> dict[str, str]:
    """Return the entity id of each author chain id, through its most frequent label chain id."""
    labels = Counter(zip(as_list(cif.get("_atom_site.auth_asym_id")),
                         as_list(cif.get("_atom_site.label_asym_id")),
                         as_list(cif.get("_atom_site.group_PDB"))))
    label_of: dict[str, str] = {}
    for (auth, label, group), _ in labels.most_common():
        if group == "ATOM":
            label_of.setdefault(auth, label)
    entity_of_label = dict(zip(as_list(cif.get("_struct_asym.id")),
                               as_list(cif.get("_struct_asym.entity_id"))))
    return {auth: entity_of_label[label] for auth, label in label_of.items()
            if label in entity_of_label}


def observed_sequence(chain: Chain) -> str:
    """Return the one-letter sequence of the protein residues of a chain."""
    return "".join(PROTEIN_3TO1[residue.get_resname().strip().upper()]
                   for residue in chain if residue.get_resname().strip().upper() in PROTEIN_3TO1
                   and residue.id[0] != "W")


def map_to_reference(aligner: PairwiseAligner, reference: str, observed: str) -> dict[int, int]:
    """Return {observed index: reference index} (0-based) of the aligned residues."""
    if not reference or not observed:
        return {}
    alignment = aligner.align(reference, observed)[0]
    return {int(obs): int(ref) for ref, obs in alignment.indices.T if ref >= 0 and obs >= 0}


def gap_summary(mapping: dict[int, int], reference_length: int) -> list:
    """Return the coverage, terminal gaps and internal gaps of a mapped chain."""
    positions = sorted(mapping.values())
    gaps = [after - before - 1 for before, after in zip(positions, positions[1:])
            if after - before > 1]
    first = positions[0] if positions else 0
    last = positions[-1] if positions else -1
    return [len(positions), round(len(positions) / max(1, reference_length), 4), first,
            reference_length - 1 - last, len(gaps), sum(gaps), max(gaps, default=0),
            ",".join(map(str, gaps))]


def main() -> None:
    """Align every chain of the kept cases and save the alignment files."""
    announce("db55_alignment.py")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-chains", type=Path, required=True, help="case_chains.tsv")
    parser.add_argument("--mmcif-dir", type=Path, required=True, help="downloaded mmCIF files")
    parser.add_argument("--output-dir", type=Path, required=True, help="alignment output directory")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    needed: dict[str, set[str]] = defaultdict(set)
    with open(args.case_chains, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            for chain_file in row["chain_files"].split():
                pdb_id, chain_id = chain_file.removesuffix(".pdb").split("_")
                needed[pdb_id].add(chain_id)

    aligner = PairwiseAligner(mode="global", match_score=MATCH_SCORE,
                              mismatch_score=MISMATCH_SCORE, open_gap_score=GAP_OPEN_SCORE,
                              extend_gap_score=GAP_EXTEND_SCORE)
    out = args.output_dir
    with (open(out / "chain_alignment.tsv", "w") as alignment_file,
          open(out / "residue_mapping.tsv", "w") as mapping_file,
          open(out / "chain_gaps.tsv", "w") as gaps_file,
          open(out / "sequences.fasta", "w") as fasta_file):
        alignment_file.write("pdb\tchain\tentity_id\tobserved_length\treference_length\t"
                             "mapped_residues\tobserved_sequence\treference_sequence\n")
        mapping_file.write("pdb\tchain\tobserved_index\treference_index\n")
        gaps_file.write("\t".join(GAP_COLUMNS) + "\n")
        for index, (pdb_id, chain_ids) in enumerate(sorted(needed.items()), start=1):
            cif_path = args.mmcif_dir / f"{pdb_id}.cif"
            cif = MMCIF2Dict(str(cif_path))
            model = next(MMCIFParser(QUIET=True).get_structure(pdb_id, cif_path).get_models())
            references, entities = entity_references(cif), chain_entities(cif)
            for chain_id in sorted(chain_ids):
                entity_id = entities.get(chain_id, "")
                reference = references.get(entity_id, "")
                observed = observed_sequence(model[chain_id])
                mapping = map_to_reference(aligner, reference, observed)
                alignment_file.write(f"{pdb_id}\t{chain_id}\t{entity_id}\t{len(observed)}\t"
                                     f"{len(reference)}\t{len(mapping)}\t{observed}\t{reference}\n")
                mapping_file.writelines(f"{pdb_id}\t{chain_id}\t{obs}\t{ref}\n"
                                        for obs, ref in sorted(mapping.items()))
                summary = gap_summary(mapping, len(reference))
                gaps_file.write("\t".join(map(str, [pdb_id, chain_id, len(observed),
                                                    len(reference)] + summary)) + "\n")
                fasta_file.write(f">{pdb_id}_{chain_id}\n{reference}\n")
            if index % 100 == 0:
                print(f"[INFO] {index}/{len(needed)} entries aligned", flush=True)
    print(f"{len(needed)} entries aligned -> {out}")


if __name__ == "__main__":
    main()
