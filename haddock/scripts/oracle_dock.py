#!/usr/bin/env python3
"""Oracle HADDOCK3 docking of one DB5.5 complex.

The unbound receptor and ligand are docked with restraints taken from the contacts of the bound
complex: every pair of residues with CA atoms closer than the cutoff becomes one unambiguous
CA-CA restraint (distance, lower and upper corrections of --distance), mapped onto the unbound
chains through their reference positions. The models are scored against the bound complex.
"""
import json

from docking_common import build_docking, case_name, common_parser, read_case, run_docking
from run_info import announce

PROTOCOL = "oracle"


def main() -> None:
    """Dock one complex with the oracle protocol and write its tables."""
    announce("oracle_dock.py")
    parser = common_parser(__doc__.split("\n")[0])
    parser.add_argument("--cutoff-nm", type=float, required=True, help="CA-CA contact cutoff")
    parser.add_argument("--distance", type=float, nargs=3, required=True,
                        metavar=("DIST", "LOWER", "UPPER"),
                        help="restraint distance and corrections")
    args = parser.parse_args()

    case = read_case(args.complexes, args.complex)
    name = case_name(args.complex)
    run_dir = args.output_dir / f"{name}_{PROTOCOL}"
    docking = build_docking(case, args.chains_dir, run_dir, PROTOCOL, args.seed,
                            json.loads(args.module_params))
    docking.restraint_atom = "CA"  # CA-CA distances, as the contacts are defined
    # patch_gap=0: contacts are never merged, so there is one restraint per residue pair
    docking.add_contact_restraints(kind="unambiguous", cutoff=args.cutoff_nm, scheme="ca",
                                   patch_gap=0, distance=tuple(args.distance))
    run_docking(docking, run_dir / "tables", name, PROTOCOL)


if __name__ == "__main__":
    main()
