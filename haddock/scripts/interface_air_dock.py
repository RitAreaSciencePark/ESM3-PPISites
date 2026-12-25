#!/usr/bin/env python3
"""Benchmark-protocol HADDOCK3 docking of one DB5.5 complex (interface-air).

The protocol of the official HADDOCK benchmark (BM5-clean, haddock3-scripts/unbound-bench.yaml):
the residues of the true interface of the bound complex become ambiguous interaction restraints
at a 5 A cutoff, 1000 rigid-body models are reduced to 200, refined semi-flexibly and minimised.
Unlike the oracle protocol it gives the docking the identity of the interface residues, not the
contact map, which is what published benchmark numbers are based on.
"""
import json

from docking_common import build_docking, case_name, common_parser, read_case, run_docking
from run_info import announce

PROTOCOL = "interface-air"


def main() -> None:
    """Dock one complex with the benchmark protocol and write its tables."""
    announce("interface_air_dock.py")
    parser = common_parser(__doc__.split("\n")[0])
    parser.add_argument("--cutoff-nm", type=float, required=True,
                        help="interface cutoff in nm (0.5 = the 5 A of the benchmark)")
    parser.add_argument("--distance", type=float, nargs=3, required=True,
                        metavar=("DIST", "LOWER", "UPPER"),
                        help="restraint distance and corrections")
    args = parser.parse_args()

    case = read_case(args.complexes, args.complex)
    name = case_name(args.complex)
    run_dir = args.output_dir / f"{name}_{PROTOCOL}"
    docking = build_docking(case, args.chains_dir, run_dir, PROTOCOL, args.seed,
                            json.loads(args.module_params))
    # sidechain scheme: the heavy-atom contacts the benchmark's true interface is defined on
    docking.add_contact_restraints(kind="ambiguous", cutoff=args.cutoff_nm, scheme="sidechain",
                                   distance=tuple(args.distance))
    run_docking(docking, run_dir / "tables", name, PROTOCOL)


if __name__ == "__main__":
    main()
