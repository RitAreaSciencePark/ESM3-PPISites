#!/usr/bin/env python3
"""Generate ESM3 structures (PDB files) from the sequences of a split CSV.

The CSV has a header row, the protein id in the first column and the
sequence, with comma separated letters, in the second one.  Structures
that already exist are not generated again.
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig
from tqdm import tqdm

from run_info import announce

MODEL_NAME = "esm3-open"
NUM_STEPS = 8
SEED = 42


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch for reproducible generation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_sequences(csv_path: Path) -> list:
    """Return the (protein id, sequence) pairs of a split CSV."""
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        return [(row[0].strip(), row[1].replace(",", "").strip())
                for row in reader if len(row) >= 2]


def load_model(device: str) -> ESM3:
    """Load the ESM3 model on the device, in evaluation mode."""
    return ESM3.from_pretrained(MODEL_NAME).to(device).eval()


def generate_structure(model: ESM3, sequence: str, pdb_path: Path) -> None:
    """Generate the structure of one sequence and write it as PDB."""
    protein = ESMProtein(sequence=sequence)
    with torch.no_grad():
        protein = model.generate(
            protein, GenerationConfig(track="structure", num_steps=NUM_STEPS))
    protein.to_pdb(str(pdb_path))


def main() -> None:
    """Generate the missing structures of a CSV into the output folder."""
    announce("extraction.py")
    args = build_parser().parse_args()
    args.output_folder.mkdir(parents=True, exist_ok=True)
    pending = [
        (protein_id, sequence, args.output_folder / f"{protein_id}_esm3.pdb")
        for protein_id, sequence in read_sequences(args.input_csv)
        if not (args.output_folder / f"{protein_id}_esm3.pdb").exists()]
    print(f"{len(pending)} structures to generate")
    if not pending:
        return
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    for protein_id, sequence, pdb_path in tqdm(pending):
        try:
            generate_structure(model, sequence, pdb_path)
        except Exception as error:
            print(f"Failed to generate structure for {protein_id}: {error}")


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input_csv", type=Path,
                        help="split csv: id, sequence (comma separated)")
    parser.add_argument("output_folder", type=Path,
                        help="folder where <id>_esm3.pdb files are written")
    return parser


if __name__ == "__main__":
    main()
