"""Shared state of SyncedStructure, declared once so that every mixin is type-checked against it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from Bio.Align import PairwiseAligner
    from Bio.PDB.Model import Model
    from Bio.PDB.Structure import Structure

    from .chains import ChainRecord

###################################### SHARED STATE


class StructureState:
    """Attributes set by SyncedStructure.__init__ and the methods mixins call on each other.

    Each method the mixins call on each other resolves at runtime to the mixin that defines it.

    Attributes:
        structure: Underlying Biopython structure.
        model: First model of the structure, the one analysed.
        structure_id: Identifier used in tables and output names.
        file_format: Source format, 'cif' or 'pdb'.
        mmcif_dict: Parsed mmCIF dictionary, empty for PDB input.
        default_entity_id: Entity ID used when mmCIF metadata is missing.
        config: Resolved configuration values.
        key_by: 'auth' or 'label', the chain ID used as key.
        chains: Chain records by chain key.
    """

    structure: Structure
    model: Model
    structure_id: str
    file_format: str
    mmcif_dict: dict[str, Any]
    default_entity_id: str | None
    config: dict[str, Any]
    key_by: str
    chains: dict[str, ChainRecord]
    _global_aligner: PairwiseAligner
    _local_aligner: PairwiseAligner
    _alignment_cache: dict[str, Any]
    _interface_cache: dict[tuple[Any, ...], Any]
    _auth_to_label: dict[str, str]
    _label_to_auth: dict[str, str]
    _reference_by_entity: dict[str, str]
    _entity_by_chain: dict[str, str]
    _external_refs: dict[str, list[str]]
