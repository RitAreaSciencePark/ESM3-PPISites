"""C-alpha and sidechain contact detection, contact strings, and contact summaries with label and
author chain IDs."""

from __future__ import annotations

###################################### IMPORTS AND CONSTANTS

import warnings
from typing import TYPE_CHECKING, Any

import mdtraj as md
import numpy as np
import pandas as pd

from ._types import ChainRefs, Moieties, Record
from .base import StructureState
from .constants import (
    ANGSTROM_PER_NM,
    BACKBONE_ATOMS,
    CONTACT_COLUMNS,
    CONTACT_SCHEMES,
    CONTACT_TYPES,
    CONTACTS_CUTOFF_NM,
    DEFAULT_CONTACT_MOIETIES,
    DEFAULT_CONTACT_TYPE,
    MD_SCHEMES,
    MOIETIES,
    MOIETY_NUCLEIC,
    MOIETY_PROTEIN,
    NUCLEIC_PHOSPHATE_ATOMS,
)
from .residues import is_heavy_atom, contact_point_coord

if TYPE_CHECKING:
    from collections.abc import Callable

    from Bio.PDB.Atom import Atom
    from Bio.PDB.Residue import Residue

###################################### CONTACT ARGUMENTS


def _sidechain_atoms(residue: Residue, moiety: str) -> list[Atom]:
    """Return the heavy sidechain atoms of a protein residue or the heavy base atoms of a
    nucleotide.

    Args:
        residue: Biopython residue.
        moiety: Biomolecule type of the residue.

    Returns:
        The atoms; empty for other moieties and for residues without such atoms, such as glycine.
    """
    backbone: Callable[[str], bool]
    if moiety == MOIETY_PROTEIN:

        def backbone(name: str) -> bool:
            """Return whether an atom name belongs to the protein backbone."""
            return name in BACKBONE_ATOMS

    elif moiety == MOIETY_NUCLEIC:

        def backbone(name: str) -> bool:
            """Return whether an atom name belongs to the nucleic acid backbone."""
            return name in NUCLEIC_PHOSPHATE_ATOMS or "'" in name or "*" in name

    else:
        return []
    return [
        atom
        for atom in residue.get_atoms()
        if not backbone(atom.get_id().strip()) and is_heavy_atom(atom)
    ]


def _check_contact_args(cutoff: float, contact_type: str, scheme: str, moieties: Moieties) -> None:
    """Validate contact arguments.

    Args:
        cutoff: Distance cutoff in nm.
        contact_type: 'inter', 'intra', or 'all'.
        scheme: Contact scheme.
        moieties: Biomolecule types.

    Raises:
        ValueError: If any argument is invalid.
    """
    if cutoff <= 0:
        raise ValueError("cutoff must be greater than zero.")
    if contact_type not in CONTACT_TYPES:
        raise ValueError(f"contact_type must be one of {CONTACT_TYPES}.")
    if scheme not in CONTACT_SCHEMES:
        raise ValueError(f"scheme must be one of {CONTACT_SCHEMES}.")
    if not set(moieties) <= set(MOIETIES):
        raise ValueError(f"moieties must be a subset of {MOIETIES}.")


def _pair_mask(same_chain: np.ndarray, contact_type: str) -> np.ndarray:
    """Select residue pairs of the requested contact type.

    Args:
        same_chain: Boolean array, True where both residues of a pair are in the same chain.
        contact_type: 'inter', 'intra', or 'all'.

    Returns:
        Boolean mask over the pairs.
    """
    if contact_type == "all":
        return np.ones_like(same_chain, dtype=bool)
    return same_chain if contact_type == "intra" else ~same_chain


###################################### CONTACT POINTS AND TRAJECTORY


class ContactMixin(StructureState):
    """Contact points, contact detection with MDTraj, and contact strings."""

    def _contact_records(
        self, chain_ids: ChainRefs | None = None, moieties: Moieties = DEFAULT_CONTACT_MOIETIES
    ) -> list[Record]:
        """Collect one record per residue of the given moieties that has a contact point.

        Args:
            chain_ids: Chain keys to include, or None for all.
            moieties: Biomolecule types to include, from MOIETIES.

        Returns:
            Records with the chain key, both chain IDs, 0-based sequence index (None for
            hetero residues),
            residue number and name, moiety, residue, and contact point in A.
        """
        selected = None if chain_ids is None else {str(c) for c in chain_ids}
        records = []
        for key, data in self.chains.items():
            if selected is not None and key not in selected:
                continue
            residues: list[tuple[int | None, Residue, str]] = [
                (index, residue, moiety)
                for index, (residue, moiety) in enumerate(zip(data.residues, data.moieties))
            ]
            residues += [(None, residue, moiety) for residue, moiety in data.hetero]
            for index, residue, moiety in residues:
                if moiety not in moieties:
                    continue
                point = contact_point_coord(residue, moiety)
                if point is not None:
                    records.append(
                        {
                            "key": key,
                            "chain_id": data.chain_id,
                            "auth_chain_id": data.auth_chain_id,
                            "sequence_index": index,
                            "resnum": int(residue.id[1]),
                            "resname": residue.resname.strip().upper(),
                            "moiety": moiety,
                            "residue": residue,
                            "point": point,
                        }
                    )
        return records

    @staticmethod
    def _make_trajectory(records: list[Record], scheme: str = "ca") -> md.Trajectory:
        """Build a one-frame MDTraj trajectory in nm with one MDTraj residue per record.

        With 'ca', each residue is one atom named CA at its contact point. With 'sidechain',
        protein residues
        contribute their heavy sidechain atoms and nucleotides their heavy base atoms;
        residues without such atoms
        (such as Gly) and other moieties contribute one CP atom at their contact point.

        Args:
            records: Records from _contact_records.
            scheme: 'ca' or 'sidechain'.

        Returns:
            The trajectory.

        Raises:
            ValueError: If there are no records.
        """
        if not records:
            raise ValueError(
                "No contact points found in the selected chains for the requested moieties."
            )
        topology = md.Topology()
        md_chains: dict[str, Any] = {}
        coordinates = []
        for record in records:
            if record["key"] not in md_chains:
                md_chains[record["key"]] = topology.add_chain(chain_id=record["key"])
            md_residue = topology.add_residue(
                record["resname"], md_chains[record["key"]], resSeq=record["resnum"]
            )
            residue = record["residue"]
            atoms = _sidechain_atoms(residue, record["moiety"]) if scheme == "sidechain" else []
            if atoms:
                for atom in atoms:
                    letters = "".join(char for char in atom.get_id() if char.isalpha())
                    symbol = (atom.element or letters[:1] or "C").strip().capitalize()
                    topology.add_atom(
                        atom.get_id().strip(), md.element.get_by_symbol(symbol), md_residue
                    )
                    coordinates.append(atom.coord)
            else:
                topology.add_atom("CA" if scheme == "ca" else "CP", md.element.carbon, md_residue)
                coordinates.append(record["point"])
        xyz = np.asarray(coordinates, dtype=np.float32)[None, :, :] / ANGSTROM_PER_NM
        return md.Trajectory(xyz=xyz, topology=topology)

    ###################################### CONTACTS

    def contact_table(
        self,
        cutoff: float = CONTACTS_CUTOFF_NM,
        contact_type: str = DEFAULT_CONTACT_TYPE,
        chain_ids: ChainRefs | None = None,
        scheme: str = "ca",
        moieties: Moieties = DEFAULT_CONTACT_MOIETIES,
    ) -> pd.DataFrame:
        """Find residue pairs closer than the cutoff.

        Args:
            cutoff: Distance cutoff in nm.
            contact_type: 'inter', 'intra', or 'all'.
            chain_ids: Chains to include, or None for all.
            scheme: 'ca' (one contact point per residue) or 'sidechain' (protein
                sidechain and nucleotide base
                atoms, plus one contact point per other residue).
            moieties: Biomolecule types to include, from MOIETIES. Hetero residues have
                no sequence index.

        Returns:
            One row per contact, with 1-based sequence indices.
        """
        _check_contact_args(cutoff, contact_type, scheme, moieties)
        if chain_ids is not None:
            chain_ids = [self._chain_key(chain_id) for chain_id in chain_ids]
        records = self._contact_records(chain_ids, tuple(moieties))
        trajectory = self._make_trajectory(records, scheme)
        keys = np.array([record["key"] for record in records])
        first, second = np.triu_indices(len(records), k=1)
        keep = _pair_mask(keys[first] == keys[second], contact_type)
        pairs = np.column_stack([first[keep], second[keep]])
        if not len(pairs):
            return pd.DataFrame(columns=CONTACT_COLUMNS)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=".*No alpha carbon.*")
            distances, residue_pairs = md.compute_contacts(
                trajectory,
                contacts=pairs,
                scheme=MD_SCHEMES[scheme],
                ignore_nonprotein=False,
                periodic=False,
            )
        rows = []
        for (i, j), distance in zip(residue_pairs, distances[0]):
            if distance > cutoff:
                continue
            a, b = records[int(i)], records[int(j)]
            row: Record = {}
            for side, record in (("a", a), ("b", b)):
                index = record["sequence_index"]
                row.update(
                    {
                        f"chain_key_{side}": record["key"],
                        f"chain_{side}": record["chain_id"],
                        f"auth_chain_{side}": record["auth_chain_id"],
                        f"resnum_{side}": record["resnum"],
                        f"resname_{side}": record["resname"],
                        f"sequence_index_{side}": None if index is None else index + 1,
                        f"moiety_{side}": record["moiety"],
                    }
                )
            row["min_distance_nm"] = round(float(distance), 4)
            row["contact_type"] = "intra" if a["key"] == b["key"] else "inter"
            rows.append(row)
        frame = pd.DataFrame(rows, columns=CONTACT_COLUMNS)
        return frame.astype({"sequence_index_a": "Int64", "sequence_index_b": "Int64"})

    ###################################### CONTACT STRINGS
