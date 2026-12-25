"""Chain lifecycle, sequence mapping, chain renaming, external references, and per-chain summaries
keyed by author IDs with label IDs alongside."""

from __future__ import annotations

###################################### IMPORTS AND CONSTANTS

import copy
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ._types import ChainRefs, Self
from .base import StructureState
from .constants import (
    COORD_BLOCK_ROWS,
)
from .residues import split_residues
from .sequence import clean_sequence, one_letter_code
from .utils import blocked_distances, log_info

if TYPE_CHECKING:
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Residue import Residue

###################################### CHAIN RECORD


@dataclass
class ChainRecord:
    """State of one loaded chain.

    Sequence indices are 0-based. Values of sequence_index_to_ref_index are 0-based reference
    indices.

    Attributes:
        chain: Biopython chain.
        chain_id: Label chain ID.
        auth_chain_id: Author chain ID.
        entity_id: Entity ID, or None if unknown.
        residues: Polymer residues in chain order.
        moieties: Moiety of each polymer residue.
        hetero: (residue, moiety) pairs of ligands, ions, and water.
        sequence: Observed one-letter sequence.
        reference_sequence: Reference one-letter sequence.
        metadata: User-defined values.
        external_ref: User-set external reference, or None.
        refseq_id: User-set reference sequence ID, or None.
        sequence_index_to_ref_index: Observed-to-reference index map.
    """

    chain: Chain
    chain_id: str
    auth_chain_id: str
    entity_id: str | None
    residues: list[Residue]
    moieties: list[str]
    hetero: list[tuple[Residue, str]]
    sequence: str
    reference_sequence: str
    metadata: dict[str, Any] = field(default_factory=dict)
    external_ref: str | None = None
    refseq_id: str | None = None
    sequence_index_to_ref_index: dict[int, int] = field(default_factory=dict)


###################################### CHAIN MANAGEMENT


class ChainMixin(StructureState):
    """Chain lifecycle, reference sequence mapping, chain renaming, and per-chain summaries."""

    def _chain_key(self, chain_id: str) -> str:
        """Return the chain key matching a key, label ID, or author ID.

        Args:
            chain_id: Chain key, label ID, or author ID.

        Returns:
            The chain key.

        Raises:
            KeyError: If no loaded chain matches.
        """
        chain_id = str(chain_id)
        if chain_id in self.chains:
            return chain_id
        for attribute in ("chain_id", "auth_chain_id"):
            for key, data in self.chains.items():
                if getattr(data, attribute) == chain_id:
                    return key
        raise KeyError(f"Unknown chain: {chain_id}")

    def _reference_index_map(self, sequence: str, reference: str) -> dict[int, int]:
        """Map observed to reference positions with a global alignment; the only such
        mapping in the package.

        Args:
            sequence: Observed sequence.
            reference: Reference sequence.

        Returns:
            {observed 0-based index: reference 0-based index}; public tables report them 1-based.
        """
        if not sequence or not reference:
            return {}
        alignment = self._global_aligner.align(reference, sequence)[0]
        return {
            int(seq_index): int(ref_index)
            for ref_index, seq_index in alignment.indices.T
            if ref_index >= 0 and seq_index >= 0
        }

    def _make_chain_record(
        self,
        chain: Chain,
        reference_sequence: str | None = None,
        entity_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        external_ref: str | None = None,
        refseq_id: str | None = None,
        previous: ChainRecord | None = None,
    ) -> ChainRecord:
        """Build the record of a chain from its residues and metadata.

        The mapping is rebuilt by global alignment, except that a previous record's mapping
        is kept when the
        observed and reference sequences are unchanged, so mappings set by
        apply_reference_numbering or left empty
        by set_reference_sequence(remap=False) survive later chain changes.

        Args:
            chain: Biopython chain, keyed by its chain key.
            reference_sequence: Reference sequence, or None to use mmCIF metadata.
            entity_id: Entity ID, or None to resolve it automatically.
            metadata: User metadata, or None.
            external_ref: User-set external reference, or None to use the mmCIF reference.
            refseq_id: User-set reference sequence ID, or None to fall back to the
                external reference.
            previous: Earlier record of the same chain, or None.

        Returns:
            The chain record, with its observed-to-reference mapping.
        """
        key = str(chain.id)
        polymer, hetero = split_residues(chain)
        if reference_sequence is None:
            reference_sequence = self._entity_reference(key)
        sequence = "".join(one_letter_code(residue, moiety) for residue, moiety in polymer)
        reference_sequence = clean_sequence(reference_sequence)
        record = ChainRecord(
            chain=chain,
            chain_id=self._label_id(key),
            auth_chain_id=self._auth_id(key),
            entity_id=self._resolve_entity_id(key, entity_id),
            residues=[residue for residue, _ in polymer],
            moieties=[moiety for _, moiety in polymer],
            hetero=hetero,
            sequence=sequence,
            reference_sequence=reference_sequence,
            metadata=dict(metadata or {}),
            external_ref=external_ref,
            refseq_id=refseq_id,
        )
        if previous is not None and (previous.sequence, previous.reference_sequence) == (
            sequence,
            reference_sequence,
        ):
            record.sequence_index_to_ref_index = dict(previous.sequence_index_to_ref_index)
        else:
            record.sequence_index_to_ref_index = self._reference_index_map(
                sequence, reference_sequence
            )
        return record

    def _build_chains(self) -> None:
        """Rebuild chain records from the model, keeping the user-set values of existing chains."""
        previous = self.chains
        rebuilt = {}
        for chain in self.model.get_chains():
            key = str(chain.id)
            old = previous.get(key)
            kept: dict[str, Any] = (
                {}
                if old is None
                else {
                    "reference_sequence": old.reference_sequence,
                    "entity_id": old.entity_id,
                    "metadata": old.metadata,
                    "external_ref": old.external_ref,
                    "refseq_id": old.refseq_id,
                    "previous": old,
                }
            )
            rebuilt[key] = self._make_chain_record(chain, **kept)
        self.chains = rebuilt
        self._interface_cache.clear()

    @property
    def chain_ids(self) -> list[str]:
        """List of loaded chain keys."""
        return list(self.chains)

    def __getitem__(self, chain_id: str) -> ChainRecord:
        """Return the record of a chain.

        Args:
            chain_id: Chain key, label ID, or author ID.

        Returns:
            The chain record.
        """
        return self.chains[self._chain_key(chain_id)]

    def __iter__(self) -> Iterator[ChainRecord]:
        """Iterate over chain records.

        Returns:
            An iterator over the chain records.
        """
        return iter(self.chains.values())

    def __len__(self) -> int:
        """Return the number of loaded chains.

        Returns:
            The number of chains.
        """
        return len(self.chains)

    def __contains__(self, chain_id: object) -> bool:
        """Return True if the chain is loaded.

        Args:
            chain_id: Chain key, label ID, or author ID.

        Returns:
            Whether a loaded chain matches.
        """
        try:
            self._chain_key(str(chain_id))
            return True
        except KeyError:
            return False

    def get_accession(self, chain_id: str) -> str | None:
        """Return the external reference of a chain: the user-set value, else the mmCIF accession.

        Args:
            chain_id: Chain key, label ID, or author ID.

        Returns:
            The reference, or None if there is none.
        """
        data = self.chains[self._chain_key(chain_id)]
        if data.external_ref:
            return data.external_ref
        return ", ".join(self._external_refs.get(data.entity_id or "", [])) or None

    def set_accession(self, chain_id: str, accession: str | None) -> Self:
        """Set a chain's external accession, overriding the mmCIF value in tables (column
        external_ref).

        Args:
            chain_id: Chain key, label ID, or author ID.
            accession: External accession, or None to fall back to the mmCIF reference.

        Returns:
            This structure.
        """
        chain_id = self._chain_key(chain_id)
        self.chains[chain_id].external_ref = None if accession is None else str(accession)
        return self

    def set_chain_metadata(self, chain_id: str, key: str, value: Any) -> Self:
        """Store a user-defined value on a chain.

        Args:
            chain_id: Chain key, label ID, or author ID.
            key: Metadata key.
            value: Value to store.

        Returns:
            This structure.
        """
        self.chains[self._chain_key(chain_id)].metadata[str(key)] = value
        return self

    def set_entity_id(self, chain_id: str, entity_id: str) -> Self:
        """Set a chain's entity ID.

        Args:
            chain_id: Chain key, label ID, or author ID.
            entity_id: New entity identifier.

        Returns:
            This structure.
        """
        self.chains[self._chain_key(chain_id)].entity_id = str(entity_id)
        return self

    def set_reference_sequence(self, chain_id: str, sequence: str, remap: bool = True) -> Self:
        """Set a chain's reference sequence, optionally rebuilding its mapping.

        Args:
            chain_id: Chain key, label ID, or author ID.
            sequence: New reference sequence.
            remap: Whether to rebuild the mapping.

        Returns:
            This structure.
        """
        chain_id = self._chain_key(chain_id)
        data = self.chains[chain_id]
        data.reference_sequence = clean_sequence(sequence)
        if remap:
            data.sequence_index_to_ref_index = self._reference_index_map(
                data.sequence, data.reference_sequence
            )
        else:
            data.sequence_index_to_ref_index = {}
            log_info(f"{self.structure_id}: {chain_id} has no residue mapping until remapped.")
        return self

    def _apply_chain_options(
        self,
        chain_id: str,
        reference_sequence: str | None,
        entity_id: str | None,
        metadata: Mapping[str, Any] | None,
    ) -> None:
        """Apply optional reference, entity, and metadata values to a chain.

        Args:
            chain_id: Chain key, label ID, or author ID.
            reference_sequence: Reference sequence, or None.
            entity_id: Entity ID, or None.
            metadata: Metadata values, or None.
        """
        chain_id = self._chain_key(chain_id)
        if reference_sequence is not None:
            self.set_reference_sequence(chain_id, reference_sequence)
        if entity_id is not None:
            self.set_entity_id(chain_id, entity_id)
        for key, value in (metadata or {}).items():
            self.set_chain_metadata(chain_id, key, value)

    def add_chain(
        self,
        chain: Chain,
        reference_sequence: str | None = None,
        entity_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        replace: bool = False,
    ) -> Self:
        """Add a copy of a Biopython chain, optionally replacing an existing one.

        Args:
            chain: Biopython chain.
            reference_sequence: Optional reference sequence.
            entity_id: Optional entity ID.
            metadata: Optional metadata values.
            replace: Whether to replace an existing chain with the same ID.

        Returns:
            This structure.

        Raises:
            ValueError: If the chain exists and replace is False.
        """
        key = str(chain.id)
        try:
            existing: str | None = self._chain_key(key)
        except KeyError:
            existing = None
        if existing is not None:
            if not replace:
                raise ValueError(f"Chain already exists: {key}")
            self.remove_chain(existing)
        self.model.add(copy.deepcopy(chain))
        self._build_chains()
        self._apply_chain_options(key, reference_sequence, entity_id, metadata)
        return self

    def remove_chain(self, chain_id: str) -> Self:
        """Remove a chain.

        Args:
            chain_id: Chain key, label ID, or author ID.

        Returns:
            This structure.
        """
        chain_id = self._chain_key(chain_id)
        self.model.detach_child(chain_id)
        self.chains.pop(chain_id, None)
        self._alignment_cache.pop(chain_id, None)
        self._interface_cache.clear()
        return self

    def subset_chains(self, chain_ids: ChainRefs, structure_id: str | None = None) -> Self:
        """Return a copy holding only the given chains, with their references, IDs, and metadata.

        The parent is unchanged; the mmCIF dict and aligners are shared with it, not copied.

        Args:
            chain_ids: Chains to keep: keys, label IDs, or author IDs.
            structure_id: ID of the copy, or None for '{structure_id}_{key}_{key}...'.

        Returns:
            The new structure.

        Raises:
            ValueError: If no chain is given.
        """
        keep = [self._chain_key(chain_id) for chain_id in chain_ids]
        if not keep:
            raise ValueError("subset_chains needs at least one chain.")
        shared = (self.mmcif_dict, self._global_aligner, self._local_aligner)
        child = copy.deepcopy(self, memo={id(obj): obj for obj in shared})
        for key in self.chains:
            if key not in keep:
                child.remove_chain(key)
        child.structure_id = str(
            structure_id or "_".join([self.structure_id, *dict.fromkeys(keep)])
        )
        return child

    ###################################### SEQUENCE MATCHING AND RENAMING

    ###################################### CONTACT PARTNERS

    @staticmethod
    def _coords_touch(
        coords_a: np.ndarray,
        coords_b: np.ndarray,
        cutoff: float,
        block_rows: int = COORD_BLOCK_ROWS,
    ) -> bool:
        """Return True if any point of coords_a lies within cutoff of any point of coords_b.

        Args:
            coords_a: Coordinates of the first set.
            coords_b: Coordinates of the second set, in the same unit.
            cutoff: Distance cutoff, in the same unit.
            block_rows: Number of rows of coords_a compared at once.

        Returns:
            Whether the sets touch.
        """
        if (coords_a.min(axis=0) > coords_b.max(axis=0) + cutoff).any() or (
            coords_b.min(axis=0) > coords_a.max(axis=0) + cutoff
        ).any():
            return False
        return any(
            (dist <= cutoff).any() for _, dist in blocked_distances(coords_a, coords_b, block_rows)
        )

    ###################################### SUMMARY
