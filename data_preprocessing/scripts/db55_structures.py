#!/usr/bin/env python3
"""Download the mmCIF files of the DB5.5 heterodimer table and save every involved chain.

The table lists, for each case, the bound complex (`complex`, e.g. 1AHW_AB:C) and
the two unbound structures (`pdb1`, `pdb2`, e.g. 1FGN_LH). Every referenced entry is
downloaded from RCSB once, and each involved chain is saved as {pdb_id}_{chain_id}.pdb.
Chain ids are the author ids (auth_asym_id), as used by the table. Only the first model
is used (the NMR model numbers written as 1J0S_A(6) are ignored), so that every chain
file name is unique. Only polymer (protein) atoms are written: no waters, ligands, ions or
other hetero groups, and no alternative locations other than A.

A case is skipped, and none of its exclusive chain files is kept, when any of its chains
cannot be extracted: the chain is not a protein chain of the structure, or the table gives
no chain id (e.g. 3LZT_) and the structure does not have exactly one protein chain. The
skipped cases and the reason are listed in skipped_complexes.tsv; the chain files of every kept
case are listed in case_chains.tsv.
"""
import argparse
import csv
import re
import time
import urllib.request
from pathlib import Path

from Bio.Data.PDBData import protein_letters_3to1_extended
from Bio.PDB import PDBIO, MMCIFParser, Select
from Bio.PDB.Model import Model
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue

from run_info import announce

RCSB_URL = "https://files.rcsb.org/download/{pdb_id}.cif"
REFERENCE = re.compile(r"([0-9A-Za-z]{4})_?([A-Za-z0-9:]*)")
ATTEMPTS = 3
PROTEIN_RESNAMES = frozenset(name.strip().upper() for name in protein_letters_3to1_extended)


class ChainSelect(Select):
    """Select the protein atoms of one chain, with the main alternative location only."""

    def __init__(self, chain_id: str) -> None:
        """Store the id of the chain to write."""
        self.chain_id = chain_id

    def accept_chain(self, chain: Chain) -> bool:
        """Accept only the requested chain."""
        return chain.id == self.chain_id

    def accept_residue(self, residue: Residue) -> bool:
        """Keep protein residues (standard and modified); reject waters, ligands and ions.

        Adapted from residue_class() of bio-utils-2.
        """
        return residue.id[0] != "W" and residue.get_resname().strip().upper() in PROTEIN_RESNAMES

    def accept_atom(self, atom: Atom) -> bool:
        """Keep the main alternative location only."""
        return atom.get_altloc() in (" ", "A")


def parse_reference(reference: str) -> tuple[str, list[str]]:
    """Split a table reference into the PDB id and its chain ids.

    Args:
        reference: Table entry such as 1AHW_AB:C, 1FGN_LH, 3LZT_ or 1J0S_A(6).

    Returns:
        The upper-case PDB id and the chain ids ([] when the entry has none).
    """
    match = REFERENCE.match(reference.replace("*", "").strip())
    pdb_id, chains = match.group(1).upper(), match.group(2).replace(":", "")
    return pdb_id, list(chains)


def collect_requests(table: Path) -> dict[str, set[str]]:
    """Return the chains requested for each PDB id of the table (empty set = all chains)."""
    requests: dict[str, set[str]] = {}
    with open(table, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            for column in ("complex", "pdb1", "pdb2"):
                pdb_id, chains = parse_reference(row[column])
                entry = requests.setdefault(pdb_id, set())
                entry.update(chains)
                if not chains:
                    entry.add("")
    return requests


def download_cif(pdb_id: str, mmcif_dir: Path) -> Path:
    """Download an mmCIF file from RCSB unless it exists, retrying a few times."""
    path = mmcif_dir / f"{pdb_id}.cif"
    if path.exists():
        return path
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(RCSB_URL.format(pdb_id=pdb_id), timeout=60) as response:
                path.write_bytes(response.read())
            return path
        except OSError:
            if attempt == ATTEMPTS:
                raise
            time.sleep(2 * attempt)
    return path


def renumber_sequentially(model: Model) -> None:
    """Renumber every protein residue of a model 1..n per chain, dropping insertion codes.

    Insertion codes make a residue number ambiguous (184 and 184A are different residues), which
    breaks any later numbering map and any restraint file written on those numbers. Sequential
    numbering keeps every residue and leaves the number as the only identifier.
    """
    for chain in model:
        residues = [residue for residue in chain if residue.id[0] == " "]
        for residue in residues:
            chain.detach_child(residue.id)
        for position, residue in enumerate(residues, start=1):
            residue.id = (" ", position, " ")
            chain.add(residue)


def extract_entry(cif_path: Path, requested: set[str], chains_dir: Path) -> dict[str, str | None]:
    """Write the requested protein chains of an entry as {pdb_id}_{chain_id}.pdb.

    Args:
        cif_path: mmCIF file of the entry.
        requested: Chain ids asked by the table; "" stands for a blank id, which
            resolves to the chain of a structure with exactly one protein chain.
        chains_dir: Directory of the chain files.

    Returns:
        For each requested id, the chain id written, or None when it cannot be extracted.
    """
    pdb_id = cif_path.stem
    model = next(MMCIFParser(QUIET=True).get_structure(pdb_id, cif_path).get_models())
    protein_chains = {
        chain.id for chain in model
        if any(residue.get_resname().strip().upper() in PROTEIN_RESNAMES for residue in chain)
    }
    resolved: dict[str, str | None] = {}
    for chain_id in requested:
        if chain_id == "":
            actual = next(iter(protein_chains)) if len(protein_chains) == 1 else None
        else:
            actual = chain_id if chain_id in protein_chains else None
        resolved[chain_id] = actual if actual is not None and len(actual) == 1 else None
    renumber_sequentially(model)
    writer = PDBIO()
    writer.set_structure(model)
    for actual in {value for value in resolved.values() if value is not None}:
        writer.save(str(chains_dir / f"{pdb_id}_{actual}.pdb"), ChainSelect(actual))
    return resolved


def check_cases(table: Path, resolved: dict[str, dict[str, str | None]]
                ) -> tuple[set[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the chain files needed by the extractable cases, the kept and the skipped cases.

    Args:
        table: DB5.5 heterodimer TSV.
        resolved: For each PDB id, the output of extract_entry (None for failed ids).

    Returns:
        The names of the needed chain files, (complex, chain files) of every kept case and
        (complex, reason) of every skipped case.
    """
    needed: set[str] = set()
    kept: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    with open(table, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            files, problems = set(), []
            for column in ("complex", "pdb1", "pdb2"):
                pdb_id, chains = parse_reference(row[column])
                for chain_id in chains or [""]:
                    actual = resolved.get(pdb_id, {}).get(chain_id)
                    if actual is None:
                        problems.append(f"{pdb_id}_{chain_id or '(blank)'}")
                    else:
                        files.add(f"{pdb_id}_{actual}.pdb")
            if problems:
                skipped.append((row["complex"], "chain not extractable: " + " ".join(problems)))
            else:
                needed |= files
                kept.append((row["complex"], " ".join(sorted(files))))
    return needed, kept, skipped


def main() -> None:
    """Download the structures of the table and extract the chains."""
    announce("db55_structures.py")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True, help="DB5.5 heterodimer TSV")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="output directory (mmcif/ and chains/ are created inside)")
    args = parser.parse_args()

    mmcif_dir, chains_dir = args.output_dir / "mmcif", args.output_dir / "chains"
    mmcif_dir.mkdir(parents=True, exist_ok=True)
    chains_dir.mkdir(parents=True, exist_ok=True)

    requests = collect_requests(args.table)
    resolved: dict[str, dict[str, str | None]] = {}
    failed = []
    for index, (pdb_id, chain_ids) in enumerate(sorted(requests.items()), start=1):
        try:
            resolved[pdb_id] = extract_entry(download_cif(pdb_id, mmcif_dir), chain_ids, chains_dir)
        except Exception as error:  # keep going: report all failures at the end
            failed.append(pdb_id)
            print(f"[ERROR] {pdb_id}: {error}")
        if index % 50 == 0:
            print(f"[INFO] {index}/{len(requests)} entries done", flush=True)

    needed, kept, skipped = check_cases(args.table, resolved)
    for path in chains_dir.glob("*.pdb"):
        if path.name not in needed:
            path.unlink()
    for name, header, rows in (("skipped_complexes.tsv", ["complex", "reason"], skipped),
                               ("case_chains.tsv", ["complex", "chain_files"], kept)):
        with open(args.output_dir / name, "w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(header)
            writer.writerows(rows)
    for case, reason in skipped:
        print(f"[WARNING] skipped {case}: {reason}")
    print(f"{len(requests)} entries ({len(failed)} failed), {len(skipped)} cases skipped, "
          f"{len(needed)} chain files -> {args.output_dir}")
    if failed:
        raise SystemExit(f"failed entries (download or parsing): {' '.join(failed)}")


if __name__ == "__main__":
    main()
