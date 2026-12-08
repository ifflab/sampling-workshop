#!/usr/bin/env python3
"""Build GAFF2 parameters and gas/OPC3-water Amber topologies for allyl vinyl ether (AVE).

Preserves the canonical 14-atom ordering (C1, C2, O3, C4, C5, C6, H7-H14) from
system/reactant.xyz across ave.mol2, ave.frcmod, gas.prmtop/.rst7, and
water.prmtop/.rst7.

Requires AmberTools (antechamber, parmchk2, tleap) on PATH.
"""

import argparse
import pathlib
import subprocess
import tempfile

CANONICAL_NAMES = [
    "C1", "C2", "O3", "C4", "C5", "C6",
    "H7", "H8", "H9", "H10", "H11", "H12", "H13", "H14",
]
CANONICAL_ELEMENTS = ["C", "C", "O", "C", "C", "C"] + ["H"] * 8


def xyz_to_canonical_pdb(xyz_path: pathlib.Path, pdb_path: pathlib.Path) -> None:
    lines = [l.strip() for l in xyz_path.read_text().splitlines() if l.strip()]
    nat = int(lines[0])
    if nat != 14:
        raise ValueError(f"Expected 14 atoms in {xyz_path}, got {nat}")
    pdb_lines = []
    for i, (line, name, expected_el) in enumerate(
        zip(lines[2:16], CANONICAL_NAMES, CANONICAL_ELEMENTS), start=1
    ):
        el, x, y, z = line.split()[:4]
        if el != expected_el:
            raise ValueError(f"Atom {i}: expected element {expected_el}, got {el}")
        aname = f" {name:<3s}" if len(name) < 4 else name
        pdb_lines.append(
            f"HETATM{i:5d} {aname:4s} AVE     1    "
            f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00  0.00          {el:>2s}"
        )
    pdb_lines.append("END")
    pdb_path.write_text("\n".join(pdb_lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Build GAFF2 + OPC3 topologies for AVE.")
    p.add_argument("--xyz", type=pathlib.Path, default=pathlib.Path("system/reactant.xyz"))
    p.add_argument("--outdir", type=pathlib.Path, default=pathlib.Path("system"))
    p.add_argument("--buffer", type=float, default=18.0, help="Truncated-octahedron OPC3 buffer (A)")
    args = p.parse_args()

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    xyz_path = args.xyz.resolve()

    with tempfile.TemporaryDirectory(prefix="ave_leap_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        pdb_path = tmp_dir / "reactant.pdb"
        xyz_to_canonical_pdb(xyz_path, pdb_path)

        subprocess.run(
            [
                "antechamber",
                "-i", "reactant.pdb", "-fi", "pdb",
                "-o", "ave.mol2", "-fo", "mol2",
                "-c", "bcc", "-s", "2", "-at", "gaff2",
                "-rn", "AVE", "-nc", "0", "-m", "1", "-pf", "y",
            ],
            cwd=tmp_dir,
            check=True,
        )
        subprocess.run(
            ["parmchk2", "-i", "ave.mol2", "-f", "mol2", "-o", "ave.frcmod", "-s", "gaff2"],
            cwd=tmp_dir,
            check=True,
        )
        tleap_in = (
            "source leaprc.gaff2\n"
            "source leaprc.water.opc3\n"
            "loadamberparams ave.frcmod\n"
            "mol = loadmol2 ave.mol2\n"
            "check mol\n"
            "saveamberparm mol gas.prmtop gas.rst7\n"
            f"solvateOct mol OPC3BOX {args.buffer:.1f}\n"
            "saveamberparm mol water.prmtop water_init.rst7\n"
            "quit\n"
        )
        (tmp_dir / "tleap.in").write_text(tleap_in)
        subprocess.run(["tleap", "-f", "tleap.in"], cwd=tmp_dir, check=True)

        for src, dst in [
            ("ave.mol2", "ave.mol2"),
            ("ave.frcmod", "ave.frcmod"),
            ("gas.prmtop", "gas.prmtop"),
            ("gas.rst7", "gas.rst7"),
            ("water.prmtop", "water.prmtop"),
            ("water_init.rst7", "water_init.rst7"),
        ]:
            (outdir / dst).write_bytes((tmp_dir / src).read_bytes())

    print(f"Wrote GAFF2 parameters and topologies to {outdir}")


if __name__ == "__main__":
    main()
