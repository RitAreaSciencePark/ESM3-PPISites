"""Constants, default configuration, and column schemas for synchronized structure analysis."""

###################################### IMPORTS AND CONSTANTS

from typing import Any

from Bio.Data.PDBData import nucleic_letters_3to1_extended
from Bio.PDB.Polypeptide import protein_letters_3to1_extended

RCSB_URL = "https://files.rcsb.org/download/{}.cif"
RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"
RCSB_RESOLUTION_MIN_DEFAULT = 0.0
RCSB_RESOLUTION_MAX_DEFAULT = 100.0
RCSB_COUNT_MAX_DEFAULT = 9999
RCSB_RETURN_TYPES = (
    "entry",
    "assembly",
    "polymer_entity",
    "non_polymer_entity",
    "polymer_instance",
    "mol_definition",
)
PUB_COLUMNS = [
    "pdb_id",
    "citation_id",
    "is_primary",
    "title",
    "authors",
    "journal",
    "volume",
    "page_first",
    "page_last",
    "year",
    "doi",
    "pubmed_id",
]
CONTACTS_CUTOFF_NM = 0.8
DEFAULT_CONTACT_TYPE = "inter"
CONTACT_TYPES = ("inter", "intra", "all")
# MDTraj scheme name for each contact scheme
MD_SCHEMES = {"ca": "ca", "sidechain": "closest-heavy"}
CONTACT_SCHEMES = tuple(MD_SCHEMES)
CONFIG_SECTION = "synced_structure"
DEFAULT_CONFIG = {
    "save_outdir": "data/saved",
    "aln_match_score": 1,
    "aln_mismatch_score": -1,
    "aln_open_gap_score": -2,
    "aln_extend_gap_score": -0.5,
    "interface_contact_cutoff_a": 4.5,
    "interface_score_cutoff_a": 12.0,
    "interface_block_size": 1000,
}
# Categorical palette for chains, chain pairs, and contacts across the package
PALETTE = [
    "#ECDE90",
    "#93DEB6",
    "#F1B584",
    "#76BBE2",
    "#DA919B",
    "#899E64",
    "#8E81B9",
    "#A66C58",
    "#30767A",
    "#7A5271",
]
SUPPORTED_SUFFIXES = {".pdb", ".cif", ".mmcif"}
# export_structure: accepted file_format values and the suffix each writes
STRUCTURE_FORMATS = {"cif": "cif", "mmcif": "cif", "pdb": "pdb"}
PDB_MAX_ATOMS = 99999
PDB_MIN_RESNUM, PDB_MAX_RESNUM = -999, 9999
EXPORT_SUFFIX = ".tsv"
EXPORT_SEP = "\t"
KEY_MODES = ("auth", "label")

MOIETY_PROTEIN = "protein"
MOIETY_NUCLEIC = "nucleic"
MOIETY_OTHER = "other"
MOIETIES = (MOIETY_PROTEIN, MOIETY_NUCLEIC, MOIETY_OTHER)
POLYMER_MOIETIES = (MOIETY_PROTEIN, MOIETY_NUCLEIC)
DEFAULT_CONTACT_MOIETIES = POLYMER_MOIETIES

### token dictionaries
PROTEIN_3TO1 = {k.strip().upper(): v for k, v in protein_letters_3to1_extended.items()}
NUCLEIC_TO1 = {k.strip().upper(): v for k, v in nucleic_letters_3to1_extended.items()}
PROTEIN_RESNAMES = frozenset(PROTEIN_3TO1)
NUCLEIC_RESNAMES = frozenset(NUCLEIC_TO1)
REPRESENTATIVE_ATOMS = {MOIETY_PROTEIN: ("CA",), MOIETY_NUCLEIC: ("C4'", "C1'", "P")}
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})
# phosphate atoms of a nucleotide; sugar atoms are recognized by a prime or asterisk in the name
NUCLEIC_PHOSPHATE_ATOMS = frozenset({"P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"})

ANGSTROM_PER_NM = 10.0
COORD_BLOCK_ROWS = 256
INTERFACE_ENERGY_PREFACTOR = -0.5

GLOBAL_MATCH_SCORE = 2.0
GLOBAL_MISMATCH_SCORE = -1.0
GLOBAL_GAP_OPEN_SCORE = -5.0
GLOBAL_GAP_EXTEND_SCORE = -0.5
ALN_SCORE_MISMATCH_WEIGHT = 0.5
ALN_SCORE_GAP_WEIGHT = 1.5

CONTACT_COLUMNS = [
    "chain_key_a",
    "chain_a",
    "auth_chain_a",
    "resnum_a",
    "resname_a",
    "sequence_index_a",
    "chain_key_b",
    "chain_b",
    "auth_chain_b",
    "resnum_b",
    "resname_b",
    "sequence_index_b",
    "min_distance_nm",
    "contact_type",
    "moiety_a",
    "moiety_b",
]
CONTACT_SEQUENCE_COLUMNS = [
    "structure_id",
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "sequence",
    "contacts",
    "contact_type",
    "mdtraj_scheme",
    "cutoff_nm",
]
MATCH_COLUMNS = [
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "identity_percent",
    "aligned_residues",
    "query_coverage_percent",
]
RESIDUE_COLUMNS = [
    "structure_id",
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "pdb_resnum",
    "resname",
    "sequence_index",
    "reference_index",
    "moiety",
]
MOIETY_SUMMARY_COLUMNS = [
    "structure_id",
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "moiety",
    "residues",
    "atoms",
]
MAPPING_COLUMNS = [
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "pdb_resnum",
    "sequence_index",
    "reference_index",
]
INTERFACE_COMPLEX_COLUMNS = [
    "structure_id",
    "chain_key_a",
    "chain_a",
    "auth_chain_a",
    "chain_key_b",
    "chain_b",
    "auth_chain_b",
    "len_res_a",
    "len_res_b",
    "len_atoms_a",
    "len_atoms_b",
    "dASA_A2",
    "initial_sasa_A2",
    "frac_dASA",
    "n_contacts",
    "iface_res_a",
    "iface_res_b",
    "min_dist_A",
    "contact_score",
]
INTERFACE_RESIDUE_COLUMNS = [
    "structure_id",
    "pair",
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "resid",
    "resname",
    "dSASA_A2",
    "isolated_sasa_A2",
    "rel_dSASA",
    "n_partners",
    "min_dist_A",
    "contact_energy",
    "energy_per_partner",
    "partners",
]
PAIR_STAT_COLUMNS = [
    "chain_key_a",
    "chain_a",
    "auth_chain_a",
    "chain_key_b",
    "chain_b",
    "auth_chain_b",
    "contact_type",
    "contact_pairs",
    "contacted_a",
    "contacted_b",
    "fraction_a",
    "fraction_b",
    "contact_density",
    "min_nm",
    "median_nm",
    "mean_nm",
]
PROFILE_COLUMNS = [
    "structure_id",
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "sequence_index",
    "resnum",
    "resname",
    "moiety",
    "n_contacts",
    "nearest_nm",
]
SEPARATION_COLUMNS = ["chain_key", "chain_id", "auth_chain_id", "separation", "min_distance_nm"]
MOIETY_PAIR_COLUMNS = ["moiety_pair", "contact_pairs", "median_nm", "mean_nm"]
COMPLETE_MIN_SEPARATION = 2
# Kyte-Doolittle hydropathy per one-letter residue code
KYTE_DOOLITTLE_HYDROPATHY = {
    "A": 0.62,
    "R": -2.53,
    "N": -0.78,
    "D": -0.90,
    "C": 0.29,
    "Q": -0.85,
    "E": -0.74,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "L": 1.06,
    "K": -1.50,
    "M": 0.64,
    "F": 1.19,
    "P": 0.12,
    "S": -0.18,
    "T": -0.05,
    "W": 0.81,
    "Y": 0.26,
    "V": 1.08,
}
# Tien et al. maximum accessible surface area in A^2 per three-letter residue name
TIEN_MAX_ASA = {
    "ALA": 129,
    "ARG": 274,
    "ASN": 195,
    "ASP": 193,
    "CYS": 167,
    "GLN": 225,
    "GLU": 223,
    "GLY": 104,
    "HIS": 224,
    "ILE": 197,
    "LEU": 201,
    "LYS": 236,
    "MET": 224,
    "PHE": 240,
    "PRO": 159,
    "SER": 155,
    "THR": 172,
    "TRP": 285,
    "TYR": 263,
    "VAL": 174,
}

### HADDOCK3 docking
HADDOCK_EXECUTABLE = "haddock3"
HADDOCK_METHODS = ("ab-initio", "oracle", "targeted", "interface-air")
HADDOCK_DEFAULT_SEED = 917
# one single-character segment ID per docking partner, in partner order
HADDOCK_SEGIDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
HADDOCK_NUMBERINGS = ("reference", "sequence", "author")
HADDOCK_RESTRAINT_KINDS = ("ambiguous", "unambiguous")
# (distance, lower correction, upper correction) in A: an effective distance of 0-2 A, the HADDOCK
# AIR default
HADDOCK_RESTRAINT_DISTANCE = (2.0, 2.0, 0.0)
HADDOCK_CLEARANCE_A = 10.0
HADDOCK_PATCH_GAP = 4
# residue terms per restraint line; CNS truncates long input lines (about 264 characters)
HADDOCK_TBL_TERMS_PER_LINE = 6
HADDOCK_MAX_RESID = 9999
# residue number gap left between chains merged into one segment when they are renumbered
HADDOCK_CHAIN_GAP = 10
HADDOCK_PLACEMENT_TRIALS = 200
HADDOCK_PLACEMENT_GROWTH = 1.25
# modules that run CNS and take a random seed, and those that read restraint files
HADDOCK_SEEDED_MODULES = frozenset(
    {"topoaa", "rigidbody", "flexref", "emref", "mdref", "emscoring", "mdscoring"}
)
HADDOCK_RESTRAINT_MODULES = frozenset({"rigidbody", "flexref", "emref", "mdref"})
HADDOCK_PROTECTED_GLOBALS = frozenset({"run_dir", "molecules"})
# modules that write one model per input model (times sampling_factor), and haddock3 defaults used
# for progress
HADDOCK_REFINE_MODULES = frozenset({"flexref", "emref", "mdref", "emscoring", "mdscoring"})
# modules that pass the models of the previous step on unchanged in number
HADDOCK_PASSTHROUGH_MODULES = frozenset({"clustfcc", "caprieval"})
HADDOCK_DEFAULT_SAMPLING = {"rigidbody": 1000}
HADDOCK_DEFAULT_SELECT = 200
HADDOCK_PROGRESS_SECONDS = 30.0  # seconds between model-count lines during run_haddock
HADDOCK_POLL_SECONDS = 1.0  # how often the haddock3 log is read for module start and finish
# the presets cluster the rigid-body models and refine only the best clusters;
# caprieval is appended to all
HADDOCK_PRESETS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "ab-initio": [
        ("topoaa", {}),
        ("rigidbody", {"sampling": 10000, "cmrest": True, "ranair": True}),
        ("clustfcc", {}),
        ("seletopclusts", {"top_models": 4}),
        ("emref", {"contactairs": True}),
    ],
    "oracle": [
        ("topoaa", {}),
        ("rigidbody", {"sampling": 200}),
        ("clustfcc", {}),
        ("seletopclusts", {"top_models": 4}),
        ("emref", {}),
    ],
    # The protocol of the official HADDOCK benchmark (BM5-clean, haddock3-scripts/
    # unbound-bench.yaml): ambiguous restraints over the true interface, 1000 rigid-body
    # models reduced to 200, semi-flexible refinement, then energy minimisation.
    "interface-air": [
        ("topoaa", {}),
        ("rigidbody", {"sampling": 1000}),
        ("seletop", {"select": 200}),
        ("flexref", {}),
        ("emref", {}),
        ("clustfcc", {}),
        ("seletopclusts", {"top_models": 4}),
    ],
    "targeted": [
        ("topoaa", {}),
        ("rigidbody", {"sampling": 200}),
        ("clustfcc", {}),
        ("seletopclusts", {"top_models": 4}),
        ("emref", {}),
    ],
}
# seletopclusts keeps this fraction of the clustfcc clusters, but at least
# HADDOCK_MIN_TOP_CLUSTERS (or all if fewer)
HADDOCK_TOP_CLUSTER_FRACTION = 0.2
HADDOCK_MIN_TOP_CLUSTERS = 5
HADDOCK_DEFAULT_TOP_MODELS = 10
HADDOCK_RESIDUE_MAP_COLUMNS = [
    "partner",
    "segid",
    "haddock_resid",
    "structure_id",
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "pdb_resnum",
    "icode",
    "resname",
    "sequence_index",
    "reference_index",
]
HADDOCK_RESTRAINT_COLUMNS = [
    "kind",
    "origin",
    "segid_a",
    "residues_a",
    "passive_a",
    "segid_b",
    "residues_b",
    "passive_b",
    "distance",
]
HADDOCK_PATCH_COLUMNS = [
    "patch",
    "segid_a",
    "chain_a",
    "residues_a",
    "segid_b",
    "chain_b",
    "residues_b",
    "n_pairs",
]
HADDOCK_ANALYSE_EXECUTABLE = "haddock3-analyse"
# axis labels of caprieval columns in HaddockDocking.plot_caprieval; other columns are labelled by
# name
CAPRI_LABELS = {
    "score": "HADDOCK score",
    "irmsd": "i-RMSD (Å)",
    "lrmsd": "l-RMSD (Å)",
    "ilrmsd": "il-RMSD (Å)",
    "fnat": "Fnat",
    "dockq": "DockQ",
    "caprieval_rank": "Rank",
}
HADDOCK_SCORE_COLUMNS = [
    "step",
    "model",
    "path",
    "score",
    "cluster_id",
    "cluster_rank",
    "model_cluster_rank",
    "origin",
    "seed",
]

### structure comparison (Å), CAPRI and DockQ definitions
SUPERPOSITION_ATOMS: dict[str, dict[str, tuple[str, ...]]] = {
    "ca": {"protein": ("CA",), "nucleic": ("P",)},
    "backbone": {
        "protein": ("N", "CA", "C", "O"),
        "nucleic": ("P", "O5'", "C5'", "C4'", "C3'", "O3'"),
    },
    "heavy": {},
}
CAPRI_CONTACT_A = 5.0
CAPRI_INTERFACE_A = 10.0
DOCKQ_IRMSD_SCALE_A = 1.5
DOCKQ_LRMSD_SCALE_A = 8.5
# (class, minimum fnat, maximum l-RMSD, maximum i-RMSD), best first; a model needs the fnat and
# either RMSD
CAPRI_CLASSES = (("high", 0.5, 1.0, 1.0), ("medium", 0.3, 5.0, 2.0), ("acceptable", 0.1, 10.0, 4.0))
CAPRI_INCORRECT = "incorrect"
RESIDUE_MATCH_COLUMNS = [
    "structure_id",
    "chain_key",
    "chain_id",
    "auth_chain_id",
    "pdb_resnum",
    "resname",
    "sequence_index",
    "reference_structure_id",
    "reference_chain_key",
    "reference_chain_id",
    "reference_auth_chain_id",
    "reference_pdb_resnum",
    "reference_resname",
    "reference_sequence_index",
]
CAPRI_COLUMNS = [
    "structure_id",
    "reference_structure_id",
    "receptor",
    "ligand",
    "rmsd_A",
    "irmsd_A",
    "lrmsd_A",
    "fnat",
    "fnonnat",
    "dockq",
    "capri_class",
    "n_native_contacts",
    "n_model_contacts",
    "n_interface_residues",
    "n_matched_residues",
]
