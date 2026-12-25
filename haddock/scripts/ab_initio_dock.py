#!/usr/bin/env python3
"""Ab-initio HADDOCK3 docking of one DB5.5 complex.

The unbound receptor and ligand are docked without information about the interface (random
ambiguous restraints and center-of-mass restraints, as in the HADDOCK3 ab-initio preset). The
models are scored against the bound complex.
"""
import json

from docking_common import build_docking, case_name, common_parser, read_case, run_docking
from run_info import announce

PROTOCOL = "ab-initio"


def main() -> None:
    """Dock one complex with the ab-initio protocol and write its tables."""
    announce("ab_initio_dock.py")
    args = common_parser(__doc__.split("\n")[0]).parse_args()
    case = read_case(args.complexes, args.complex)
    name = case_name(args.complex)
    run_dir = args.output_dir / f"{name}_{PROTOCOL}"
    docking = build_docking(case, args.chains_dir, run_dir, PROTOCOL, args.seed,
                            json.loads(args.module_params))
    run_docking(docking, run_dir / "tables", name, PROTOCOL)


if __name__ == "__main__":
    main()
