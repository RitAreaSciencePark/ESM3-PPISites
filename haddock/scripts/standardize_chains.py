#!/usr/bin/env python3
"""Put the chains of every selected complex into one convention, once, for every protocol.

HADDOCK applies a restraint file to whatever residue numbers the input files carry, and does not
check that the bound complex the restraints come from and the unbound partners being docked are
numbered the same way. The DB5.5 files are not: the unbound chains follow their own PDB entries.
This step therefore writes, per complex, three files in one convention:

    receptor.pdb  unbound receptor, chain Z, renumbered onto the bound complex
    ligand.pdb    unbound ligand, chain W, renumbered onto the bound complex
    bound.pdb     bound complex, chains Z (receptor) and W (ligand)

Residues of an unbound chain without a counterpart in the bound chain are kept with their own
number offset past the bound range, so nothing is silently renumbered onto a wrong position.
`numbering.tsv` records every residue of both unbound chains and the number it was given.
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from Bio.PDB import PDBIO, PDBParser, Select
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Structure import Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from structure_utils import SyncedStructure  # noqa: E402
from structure_utils.alignment import sequence_index_map  # noqa: E402

from run_info import announce  # noqa: E402

RECEPTOR_CHAIN = "Z"
LIGAND_CHAIN = "W"
UNMAPPED_OFFSET = 5000


class PolymerSelect(Select):
    """Keep polymer atoms with a blank or main alternative location."""

    def accept_residue(self, residue: object) -> bool:
        """Reject waters, ligands and ions, which the docking never uses."""
        return residue.id[0] == " "

    def accept_atom(self, atom: object) -> bool:
        """Keep one alternative location per atom."""
        return atom.get_altloc() in (" ", "A")


def load_chain(path: Path) -> Chain:
    """Return the single chain of a one-chain PDB file."""
    chain = next(PDBParser(QUIET=True).get_structure(path.stem, path)[0].get_chains())
    chain.detach_parent()
    return chain


def numbering_map(unbound: Path, bound: Path) -> Dict[int, int]:
    """Map the residue numbers of an unbound chain onto those of its bound counterpart.

    Args:
        unbound: One-chain PDB file of the unbound structure.
        bound: One-chain PDB file of the same protein in the bound complex.

    Returns:
        {unbound residue number: bound residue number} for residues with a counterpart.
    """
    unbound_chain = SyncedStructure.from_path(unbound)
    bound_chain = SyncedStructure.from_path(bound)
    source = unbound_chain.chains[next(iter(unbound_chain.chains))]
    target = bound_chain.chains[next(iter(bound_chain.chains))]
    mapping = sequence_index_map(source, target)
    return {source.residues[a].id[1]: target.residues[b].id[1] for a, b in mapping.items()}


def renumber(chain: Chain, mapping: Dict[int, int], chain_id: str) -> Tuple[Chain, List[Dict]]:
    """Rename a chain and renumber its residues; unmapped residues move past the bound range.

    Returns:
        The chain and one audit row per residue.
    """
    rows: List[Dict] = []
    taken = set(mapping.values())
    assigned: set = set()
    spare = UNMAPPED_OFFSET
    renumbered = []
    for residue in list(chain):
        if residue.id[0] != " ":
            continue
        original = residue.id[1]
        # A residue with an insertion code shares its number with another one, so the same
        # target number can come up twice; the second one is treated as unmapped.
        if original in mapping and mapping[original] not in assigned:
            new = mapping[original]
            status = "mapped"
            assigned.add(new)
        else:
            while spare in taken:
                spare += 1
            new, status = spare, "unmapped"
            taken.add(spare)
        rows.append({"chain": chain_id, "original_resnum": original, "new_resnum": new,
                     "resname": residue.get_resname(), "status": status})
        renumbered.append((residue, new))

    for residue, _ in renumbered:
        chain.detach_child(residue.id)
    for residue, new in renumbered:
        residue.id = (" ", new, " ")
        chain.add(residue)
    chain.id = chain_id
    return chain, rows


def write_structure(chains: List[Chain], output: Path) -> None:
    """Write one or more chains as a PDB file, polymer atoms only."""
    model = Model(0)
    for chain in chains:
        model.add(chain)
    structure = Structure(output.stem)
    structure.add(model)
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(output), PolymerSelect())


def standardize(case: Dict[str, str], source_dir: Path, output_root: Path) -> str:
    """Write the three standardized files and the numbering table of one complex."""
    name = str(case["complex"]).replace(":", "-")
    case_dir = output_root / name
    case_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    for role, chain_id in ((("receptor"), RECEPTOR_CHAIN), (("ligand"), LIGAND_CHAIN)):
        unbound_path = source_dir / case[f"unbound_{role}"]
        bound_path = source_dir / case[f"bound_{role}"]
        mapping = numbering_map(unbound_path, bound_path)
        chain, audit = renumber(load_chain(unbound_path), mapping, chain_id)
        write_structure([chain], case_dir / f"{role}.pdb")
        rows.extend({**row, "role": role, "unbound_file": unbound_path.name} for row in audit)

    bound_chains = []
    for role, chain_id in (("receptor", RECEPTOR_CHAIN), ("ligand", LIGAND_CHAIN)):
        chain = load_chain(source_dir / case[f"bound_{role}"])
        chain.id = chain_id
        bound_chains.append(chain)
    write_structure(bound_chains, case_dir / "bound.pdb")

    pd.DataFrame(rows).to_csv(case_dir / "numbering.tsv", sep="\t", index=False)
    mapped = sum(1 for row in rows if row["status"] == "mapped")
    return f"{case['complex']}: {mapped}/{len(rows)} unbound residues renumbered onto the bound complex"


def main() -> None:
    """Standardize every complex of the selected complexes table."""
    announce("standardize_chains.py")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--complexes", type=Path, required=True, help="selected complexes TSV")
    parser.add_argument("--chains-dir", type=Path, required=True,
                        help="folder of the chain PDBs copied by migrate_chains.py")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="folder of the standardized per-complex folders")
    args = parser.parse_args()

    table = pd.read_csv(args.complexes, sep="\t")
    for _, row in table.iterrows():
        print(standardize({str(k): v for k, v in row.to_dict().items()},
                          args.chains_dir, args.output_dir), flush=True)
    print(f"{len(table)} complexes standardized in {args.output_dir}")


if __name__ == "__main__":
    main()
