#!/usr/bin/env python3
"""Verify Stage A 18 A OPC3 box consistency, rc.json schema preservation, and downstream loaders.

Run from the repository root:
    python3 system/build/test_rc_box_update.py
"""

import argparse
import json
import math
import pathlib
import re
import sys


def read_prmtop_basic(path: pathlib.Path) -> dict:
    want = {"ATOM_NAME", "RESIDUE_LABEL", "POINTERS"}
    out, flag, fmt = {}, None, None
    with path.open() as fh:
        for ln in fh:
            if ln.startswith("%FLAG"):
                flag = ln.split()[1]
                fmt = None
                if flag in want:
                    out[flag] = []
                continue
            if ln.startswith("%FORMAT"):
                fmt = ln
                continue
            if flag not in want:
                continue
            m = re.search(r"\((\d+)([aEeIi])(\d+)", fmt)
            kind, width = m.group(2).lower(), int(m.group(3))
            s = ln.rstrip("\n")
            for i in range(0, len(s), width):
                tok = s[i : i + width]
                if not tok.strip():
                    continue
                out[flag].append(
                    tok.strip() if kind == "a" else (int(tok) if kind == "i" else float(tok))
                )
    return out


def read_rst7_coords_and_box(path: pathlib.Path):
    lines = path.read_text().splitlines()
    natom = int(lines[1].split()[0])
    box = [float(lines[-1][i : i + 12]) for i in range(0, len(lines[-1].rstrip()), 12)]
    vals = []
    for ln in lines[2:-1]:
        vals.extend(float(ln[i : i + 12]) for i in range(0, len(ln.rstrip()), 12))
        if len(vals) >= 3 * natom:
            break
    coords = [tuple(vals[3 * i : 3 * i + 3]) for i in range(natom)]
    return natom, coords, box


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Verify Stage A box resize and rc.json preservation.")
    p.add_argument("--system-dir", type=pathlib.Path, default=repo_root / "system")
    p.add_argument("--repo-root", type=pathlib.Path, default=repo_root)
    p.add_argument(
        "--baseline-rc",
        type=pathlib.Path,
        default=None,
        help="Optional baseline rc.json to verify every non-solvated_box key is completely identical.",
    )
    args = p.parse_args()

    sys_dir = args.system_dir.resolve()
    root = args.repo_root.resolve()
    rc_path = sys_dir / "rc.json"
    prmtop_path = sys_dir / "water.prmtop"
    rst7_path = sys_dir / "water.rst7"

    rc = json.loads(rc_path.read_text())
    checks = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        status = "PASS" if cond else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"{status} {name}{suffix}")
        checks.append(bool(cond))

    # 1. Baseline non-solvated_box preservation check (when provided)
    if args.baseline_rc is not None:
        base = json.loads(args.baseline_rc.resolve().read_text())
        preserved_keys = [
            "system",
            "residue_name",
            "n_solute_atoms",
            "atom_order_1based",
            "atom_order_0based",
            "rc_definition",
            "units",
            "amber_disang",
            "structures",
            "umbrella",
        ]
        check(
            "top-level key set unchanged",
            set(rc.keys()) == set(base.keys()),
            f"keys={sorted(rc.keys())}",
        )
        for k in preserved_keys:
            check(f"rc.json['{k}'] 100% identical to baseline", rc[k] == base[k])

    # 2. Core RC and umbrella invariants
    um = rc["umbrella"]
    check("umbrella has 46 windows [-2.5, 2.0]", um["n_windows"] == 46 and len(um["centers"]) == 46)
    check(
        "umbrella force constants k_amber=50, k_harmonic=100",
        um["force_constant"]["k_amber"] == 50.0 and um["force_constant"]["k_harmonic"] == 100.0,
    )
    check(
        "amber_disang iat=[3,4,1,6] rstwt=[1.0,-1.0]",
        rc["amber_disang"]["iat"] == [3, 4, 1, 6] and rc["amber_disang"]["rstwt"] == [1.0, -1.0],
    )

    # 3. Solvated box invariants (Proposal #36)
    sb = rc["solvated_box"]
    a = sb["equilibrated_box_angstrom_deg"][0]
    inscribed = a * math.sqrt(2.0 / 3.0)
    check("initial_buffer_angstrom == 18.0", sb["initial_buffer_angstrom"] == 18.0)
    check(
        "n_atoms == 14 + 3 * n_waters",
        sb["n_atoms"] == 14 + 3 * sb["n_waters"] and sb["n_waters"] >= 2000,
        f"n_atoms={sb['n_atoms']}, n_waters={sb['n_waters']}",
    )
    check(
        "inscribed_diameter_A matches a*sqrt(2/3) and >= 34.0 A",
        abs(sb["inscribed_diameter_A"] - inscribed) < 1e-3 and inscribed >= 34.0,
        f"inscribed={inscribed:.4f} A",
    )
    check(
        "inscribed diameter comfortably fits 7.17 A extended solute + 2*12 A cutoff",
        inscribed > 7.17 + 24.0 + 3.0,
        f"margin={inscribed - (7.17 + 24.0):.2f} A",
    )
    check(
        "equilibrated density in [0.97, 1.02] g/cm^3",
        0.97 <= sb["equilibrated_density_g_cm3_sander_20ps_mean"] <= 1.02
        and 0.97 <= sb["equilibrated_density_g_cm3_openmm_500ps_mean"] <= 1.02,
    )

    # 4. Consistency with water.prmtop and water.rst7
    top = read_prmtop_basic(prmtop_path)
    expected_names = [item["name"] for item in rc["atom_order_1based"]["atoms"]]
    check(
        "water.prmtop NATOM matches rc.json",
        top["POINTERS"][0] == sb["n_atoms"],
        f"prmtop={top['POINTERS'][0]}",
    )
    check("water.prmtop solute atom names match canonical order", top["ATOM_NAME"][:14] == expected_names)
    check(
        "water.prmtop residues are 1 AVE + n_waters WAT",
        top["RESIDUE_LABEL"][0] == "AVE"
        and len(top["RESIDUE_LABEL"]) == 1 + sb["n_waters"]
        and all(r == "WAT" for r in top["RESIDUE_LABEL"][1:]),
    )

    natom_rst, coords, box = read_rst7_coords_and_box(rst7_path)
    check("water.rst7 atom count matches rc.json", natom_rst == sb["n_atoms"])
    check(
        "water.rst7 box matches rc.json to 1e-5",
        all(abs(x - y) < 1e-5 for x, y in zip(box, sb["equilibrated_box_angstrom_deg"])),
    )
    rc_val = math.dist(coords[2], coords[3]) - math.dist(coords[0], coords[5])
    check(
        "water.rst7 solute RC matches rc.json to 1e-3 A",
        abs(rc_val - sb["equilibrated_solute_rc_A"]) < 1e-3,
        f"rc={rc_val:.4f} A",
    )
    max_oh_dev = 0.0
    for w in range(sb["n_waters"]):
        o, h1, h2 = coords[14 + 3 * w : 14 + 3 * w + 3]
        max_oh_dev = max(max_oh_dev, abs(math.dist(o, h1) - 0.97888), abs(math.dist(o, h2) - 0.97888))
    check("all OPC3 waters intact (O-H within 1e-3 A of 0.97888 A)", max_oh_dev < 1e-3, f"max_dev={max_oh_dev:.6f}")

    # 5. Downstream loaders (Stage B1 and Stage E)
    b1_dir = root / "scripts" / "b1"
    if (b1_dir / "b1common.py").exists():
        sys.path.insert(0, str(b1_dir))
        import b1common as bc  # noqa: E402

        loaded = bc.load_rc(str(rc_path))
        check(
            "scripts/b1/b1common.load_rc passes",
            len(loaded["centers"]) == 46 and loaded["k_amber"] == 50.0 and loaded["temperature_K"] == 300.0,
        )

    scripts_dir = root / "scripts"
    if (scripts_dir / "make_stage_e_input.py").exists():
        try:
            import numpy  # noqa: F401
        except ImportError:
            print("SKIP make_stage_e_input.read_rc_json (numpy not installed)")
        else:
            sys.path.insert(0, str(scripts_dir))
            import make_stage_e_input as mk  # noqa: E402

            centers, k_harm, temp = mk.read_rc_json(str(rc_path))
            check(
                "scripts/make_stage_e_input.read_rc_json passes",
                len(centers) == 46 and k_harm == 100.0 and temp == 300.0,
            )

    if not all(checks):
        sys.exit(1)
    print(f"ALL {len(checks)} CHECKS PASSED.")


if __name__ == "__main__":
    main()
