#!/usr/bin/env python3
"""
Extract per-residue Relative Solvent Accessibility from predicted structures.

Run this once on the machine that holds the PDB files. It writes a single
portable CSV that `zk_analysis.py --rsa_file` reads, so the analysis never
needs the structures and the SASA is never recomputed.

This file is deliberately standalone: it imports nothing from the rest of the
package, so you can copy just this one script to wherever the structures live.
It needs Biopython, numpy and pandas.

    pip install biopython
    python extract_rsa.py --pdb_dir all_zk488_esm_pdbs --out zk448_rsa.csv

Then copy `zk448_rsa.csv` back and run:

    python src/zk_analysis.py --dataset BioLiP-3433 --test_file ../data/zk448.csv \
        --id_column uniprot_id --rsa_file zk448_rsa.csv

Output columns
--------------
    protein_id       from the file name, with --suffix removed
    chain            chain identifier
    residue_number   the residue number in the PDB (what zk_analysis matches on)
    residue_index    1-based position in file order, for structures that do not
                     number residues from 1
    resname          three-letter code
    sasa             absolute solvent accessible surface, A^2
    rsa              sasa / max ASA for that residue type

One row per standard residue of every structure: a few hundred thousand rows
for a ZK448-sized set, a handful of MB.
"""

import argparse
import glob
import gzip
import os
import shutil
import sys
import tempfile
from typing import List, Sequence

import pandas as pd

# Maximum ASA per residue (Tien et al., 2013), as in the original notebook.
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 223.0, "GLU": 225.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}


def structure_files(pdb_dir: str, patterns: Sequence[str]) -> List[str]:
    """Return the sorted structure files of a directory that match any of the patterns."""
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(pdb_dir, pattern)))
    return sorted(set(files))


def protein_id_from_path(path: str, suffix: str) -> str:
    """Return the protein id of a structure file: its name without gz and suffix."""
    name = os.path.basename(path)
    if name.endswith(".gz"):
        name = name[:-3]
    if suffix and name.endswith(suffix):
        return name[: -len(suffix)]
    return os.path.splitext(name)[0]


def main() -> None:
    """Write the per-residue RSA of every structure of a directory to a CSV."""
    parser = argparse.ArgumentParser(
        description="Per-residue RSA from predicted structures, for zk_analysis.py"
    )
    parser.add_argument("--pdb_dir", required=True, help="Directory holding the structures")
    parser.add_argument("--out", default="rsa_per_residue.csv", help="Output CSV")
    parser.add_argument("--glob", default="*.pdb,*.pdb.gz,*.cif,*.cif.gz",
                        help="Comma-separated file patterns to read")
    parser.add_argument("--suffix", default="_esm3.pdb",
                        help="Removed from the file name to get the protein id, so "
                             "P12345_esm3.pdb becomes P12345. Pass '' to keep the stem.")
    parser.add_argument("--first_model_only", action="store_true", default=True,
                        help="Use only the first model of each structure (the default)")
    parser.add_argument("--all_models", dest="first_model_only", action="store_false",
                        help="Keep every model instead")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    try:
        from Bio.PDB import PDBParser, MMCIFParser
        from Bio.PDB.SASA import ShrakeRupley
    except ImportError:
        sys.exit("Biopython is required here: pip install biopython")

    if not os.path.isdir(args.pdb_dir):
        sys.exit(f"No such directory: {args.pdb_dir}")

    patterns = [p.strip() for p in args.glob.split(",") if p.strip()]
    files = structure_files(args.pdb_dir, patterns)
    if not files:
        sys.exit(f"No structure matching {patterns} in {args.pdb_dir}")
    print(f"Found {len(files)} structures in {args.pdb_dir}")

    pdb_parser = PDBParser(QUIET=True)
    cif_parser = MMCIFParser(QUIET=True)
    shrake = ShrakeRupley()

    rows = []
    failed = []
    for count, path in enumerate(files, start=1):
        protein_id = protein_id_from_path(path, args.suffix)
        is_cif = ".cif" in os.path.basename(path)
        parser_for_file = cif_parser if is_cif else pdb_parser

        temporary = None
        try:
            read_path = path
            if path.endswith(".gz"):
                suffix = ".cif" if is_cif else ".pdb"
                with gzip.open(path, "rb") as src, \
                        tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as dst:
                    shutil.copyfileobj(src, dst)
                    temporary = read_path = dst.name

            structure = parser_for_file.get_structure(protein_id, read_path)
            shrake.compute(structure)

            for model in structure:
                index = 0
                for chain in model:
                    for residue in chain:
                        resname = residue.get_resname().upper()
                        if resname not in MAX_ASA:
                            continue
                        index += 1
                        sasa = sum(getattr(atom, "sasa", 0.0) for atom in residue.get_atoms())
                        rows.append({
                            "protein_id": protein_id,
                            "chain": chain.get_id(),
                            "residue_number": residue.get_id()[1],
                            "residue_index": index,
                            "resname": resname,
                            "sasa": round(sasa, 3),
                            "rsa": round(sasa / MAX_ASA[resname], 5),
                        })
                if args.first_model_only:
                    break
        except Exception as exc:  # noqa: BLE001
            failed.append((os.path.basename(path), str(exc)))
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

        if not args.quiet and (count % 50 == 0 or count == len(files)):
            print(f"   {count}/{len(files)} structures, {len(rows)} residues", flush=True)

    if not rows:
        sys.exit("No residue could be processed; nothing written.")

    df = pd.DataFrame(rows)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"\nWrote {len(df)} residues over {df['protein_id'].nunique()} proteins to {args.out}")
    print(f"  median RSA {df['rsa'].median():.3f}, "
          f"{100 * (df['rsa'] > 0.20).mean():.1f}% above the 0.20 exposure cutoff")
    if failed:
        print(f"  {len(failed)} structure(s) failed:")
        for name, message in failed[:10]:
            print(f"     {name}: {message}")
        if len(failed) > 10:
            print(f"     ... and {len(failed) - 10} more")
    print("\nCopy this file next to the analysis and pass it as --rsa_file.")


if __name__ == "__main__":
    main()
