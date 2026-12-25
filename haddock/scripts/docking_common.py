"""Code shared by the docking protocols: the unbound partners are docked and scored against the
bound complex.

The partners are the standardized unbound receptor (chain Z) and ligand (chain W) of
standardize_chains.py, already renumbered onto the bound complex, which is the reference of
the caprieval step. Runs and tables go under <output-dir>/<complex>_<protocol>/.
"""
import argparse
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import pandas as pd
from structure_utils import HaddockDocking, SyncedStructure, core_count


RECEPTOR_CHAIN = "Z"
LIGAND_CHAIN = "W"


def case_name(complex_id: str) -> str:
    """Return the file name form of a complex id: 1ZHH_A:B -> 1ZHH_A-B."""
    return complex_id.replace(":", "-")


def read_case(complexes_tsv: Path, complex_id: str) -> Dict[str, str]:
    """Return the row of a complex in the selected complexes table."""
    table = pd.read_csv(complexes_tsv, sep="\t")
    rows = table[table["complex"] == complex_id]
    if rows.empty:
        raise SystemExit(f"ERROR: {complex_id} is not in {complexes_tsv}")
    return {str(key): value for key, value in rows.iloc[0].to_dict().items()}


def build_docking(case: Dict[str, str], chains_dir: Path, run_dir: Path, protocol: str,
                  seed: int, module_params: Dict[str, Any]) -> HaddockDocking:
    """Set up the docking of a case (partners and caprieval reference, no restraints yet).

    The three input files come from standardize_chains.py: receptor.pdb (chain Z), ligand.pdb
    (chain W) and bound.pdb (chains Z and W), all in one numbering, so restraints taken from
    the bound complex apply to the unbound partners unchanged.

    Args:
        case: Row of the selected complexes table.
        chains_dir: Folder of the standardized per-complex folders.
        run_dir: Folder of the run.
        protocol: HADDOCK3 workflow preset (oracle, ab-initio or interface-air).
        seed: Random seed of the run.
        module_params: HADDOCK3 module parameters overriding the preset.
    """
    name = case_name(case["complex"])
    case_dir = chains_dir / name
    for required in ("receptor.pdb", "ligand.pdb", "bound.pdb"):
        if not (case_dir / required).is_file():
            raise SystemExit(f"ERROR: {case_dir / required} missing: run "
                             "haddock/slurm/01_chains.slurm first")

    receptor = SyncedStructure.from_path(case_dir / "receptor.pdb")
    ligand = SyncedStructure.from_path(case_dir / "ligand.pdb")
    chain_map: Dict[Union[str, Tuple[int, str]], str] = {
        (1, RECEPTOR_CHAIN): RECEPTOR_CHAIN, (2, LIGAND_CHAIN): LIGAND_CHAIN}
    docking = HaddockDocking(
        [(receptor, RECEPTOR_CHAIN), (ligand, LIGAND_CHAIN)],
        workdir=run_dir / "run", method=protocol, seed=seed, ncores=core_count(),
        separate="auto", module_params=module_params or None, reference=None, caprieval=True)
    docking.set_reference(SyncedStructure.from_path(case_dir / "bound.pdb"), chain_map=chain_map)
    return docking


def run_docking(docking: HaddockDocking, tables_dir: Path, name: str, protocol: str) -> None:
    """Write the inputs, run HADDOCK3 and write the tables of a docking.

    The tables are the restraints, residue map, scores, final models and caprieval of the models
    and clusters, named <name>_<protocol>_<table>.tsv.
    """
    docking.export_inputs()
    docking.validate_config()
    docking.run_haddock(overwrite=True, progress=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    tables = {"restraints": docking.restraint_table(), "residue_map": docking.residue_table(),
              "scores": docking.score_table(step=None),
              "docked_models": docking.docked_model_table(step=None)}
    tables.update({f"caprieval_{key}": table
                   for key, table in docking.caprieval_tables(step=None).items()})
    for key, table in tables.items():
        table.to_csv(tables_dir / f"{name}_{protocol}_{key}.tsv", sep="\t", index=False)
    print(f"tables written to {tables_dir}")


def common_parser(description: str) -> argparse.ArgumentParser:
    """Return the argument parser with the options shared by the docking protocols."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--complex", required=True, help="complex id, e.g. 3PC8_A:C")
    parser.add_argument("--complexes", type=Path, required=True, help="selected complexes TSV")
    parser.add_argument("--chains-dir", type=Path, required=True,
                        help="folder of the standardized per-complex folders")
    parser.add_argument("--output-dir", type=Path, required=True, help="folder of the runs")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--module-params", default="{}",
                        help="JSON of HADDOCK3 module parameters, e.g. "
                             "'{\"rigidbody\": {\"sampling\": 40}}'")
    return parser
