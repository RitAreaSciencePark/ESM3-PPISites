#!/usr/bin/env python3
"""Copy the PDB chain files of the selected complexes into one folder.

The chain files (bound complex and unbound structures, one file per chain) come from
data_preprocessing/db55_structures/chains. Files shared by several cases (e.g. the unbound
chains of 1OYV_A:I and 1OYV_B:I) are copied once.
"""
import argparse
import shutil
from pathlib import Path
from typing import List

import pandas as pd

from run_info import announce

CHAIN_COLUMNS = ["bound_receptor", "bound_ligand", "unbound_receptor", "unbound_ligand"]


def chain_files(complexes: pd.DataFrame) -> List[str]:
    """Return the sorted unique chain file names listed in the complexes table."""
    return sorted({name for column in CHAIN_COLUMNS for name in complexes[column]})


def migrate(names: List[str], source_dir: Path, output_dir: Path) -> None:
    """Copy the named files from the source to the output folder; fail when any is missing."""
    missing = [name for name in names if not (source_dir / name).is_file()]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} chain file(s) not found in {source_dir}: "
                         f"{', '.join(missing)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(source_dir / name, output_dir / name)


def main() -> None:
    """Copy the chains of the selected complexes."""
    announce("migrate_chains.py")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--complexes", type=Path, required=True, help="selected complexes TSV")
    parser.add_argument("--source-dir", type=Path, required=True, help="folder of chain PDBs")
    parser.add_argument("--output-dir", type=Path, required=True, help="destination folder")
    args = parser.parse_args()

    names = chain_files(pd.read_csv(args.complexes, sep="\t"))
    migrate(names, args.source_dir, args.output_dir)
    print(f"{len(names)} chain files copied to {args.output_dir}")


if __name__ == "__main__":
    main()
