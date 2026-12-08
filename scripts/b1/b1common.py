"""Shared helpers for stage B1 (seed sampling). Standard library only.

RC = d(O3-C4) - d(C1-C6) in Angstrom (README section 1, issue #4).
Atom names follow #4/#10: C1=C2-O3-C4-C5=C6, hydrogens 7..14, solute = residue 1.

Force-constant conventions (both written to windows.json):
    k_amber     : Amber NMR restraint, E = k_amber * (RC - RC0)^2   (sander rk2 = rk3)
    k_harmonic  : E = 0.5 * k_harmonic * (RC - RC0)^2,  k_harmonic = 2 * k_amber
Units: kcal/mol/A^2.
"""

import json
import math
import re

RC_ATOMS = ("C1", "O3", "C4", "C6")
AMBER_CHARGE_UNIT = 18.2223  # prmtop CHARGE field = q[e] * 18.2223
THEORY = "DFTB2"
SLKO_SET = "mio-1-1"


# ----------------------------------------------------------------------------- rc.json
def load_rc(path):
    """Read system/rc.json in the stage A layout (#10). Every value B1 needs must be there;
    a missing or inconsistent key is an error (no defaults), so B1 cannot silently run a
    different grid or force constant from the one stage E analyses.

    Returns {"atoms": {C1, O3, C4, C6: 1-based index}, "centers": [...], "k_amber",
    "k_harmonic", "temperature_K"}.
    """
    with open(path) as fh:
        rc = json.load(fh)

    def get(*keys):
        obj = rc
        for k in keys:
            if not isinstance(obj, dict) or k not in obj:
                raise KeyError(f"{path}: missing key {'.'.join(keys)}")
            obj = obj[k]
        return obj

    order = get("atom_order_1based")
    atoms = {k: int(get("atom_order_1based", k)) for k in RC_ATOMS} if isinstance(order, dict) else None
    if atoms is None:
        raise ValueError(f"{path}: atom_order_1based must map atom names to indices")
    iat = [int(x) for x in get("amber_disang", "iat")]
    rstwt = [float(x) for x in get("amber_disang", "rstwt")]
    if iat != [atoms["O3"], atoms["C4"], atoms["C1"], atoms["C6"]] or rstwt != [1.0, -1.0]:
        raise ValueError(f"{path}: amber_disang {iat} {rstwt} does not match O3,C4,C1,C6 with rstwt 1,-1")
    if get("rc_definition").replace(" ", "") != "d(O3-C4)-d(C1-C6)":
        raise ValueError(f"{path}: unexpected rc_definition {get('rc_definition')!r}")
    centers = [float(x) for x in get("umbrella", "centers")]
    if not centers or centers != sorted(centers):
        raise ValueError(f"{path}: umbrella.centers must be a non-empty increasing list")
    k_amber = float(get("umbrella", "force_constant", "k_amber"))
    k_harmonic = float(get("umbrella", "force_constant", "k_harmonic"))
    if abs(k_harmonic - 2.0 * k_amber) > 1e-9 * max(1.0, k_harmonic):
        raise ValueError(f"{path}: k_harmonic ({k_harmonic}) != 2 * k_amber ({k_amber})")
    temperature = float(get("umbrella", "temperature_K"))
    return {"atoms": atoms, "centers": centers, "k_amber": k_amber, "k_harmonic": k_harmonic,
            "temperature_K": temperature}


# ----------------------------------------------------------------------------- geometry
def rc_value(xyz, atoms):
    """RC from a list of (x, y, z) with 1-based atom indices."""
    def d(a, b):
        p, q = xyz[atoms[a] - 1], xyz[atoms[b] - 1]
        return math.dist(p, q)
    return d("O3", "C4") - d("C1", "C6")


def read_rst7(path):
    """Coordinates (list of tuples) and box line (or None) of an Amber ASCII restart."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    natom = int(lines[1].split()[0])
    vals = []
    for ln in lines[2:]:
        vals += [float(ln[i:i + 12]) for i in range(0, len(ln.rstrip()), 12)]
    xyz = [tuple(vals[3 * i:3 * i + 3]) for i in range(natom)]
    return xyz


# ----------------------------------------------------------------------------- prmtop
def read_prmtop(path):
    """Minimal prmtop reader: returns {FLAG: list of values} for the flags B1 needs."""
    want = {"ATOM_NAME", "CHARGE", "ATOMIC_NUMBER", "RESIDUE_LABEL", "RESIDUE_POINTER", "POINTERS"}
    out, flag, fmt = {}, None, None
    with open(path) as fh:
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
            n, kind, w = int(m.group(1)), m.group(2).lower(), int(m.group(3))
            s = ln.rstrip("\n")
            for i in range(0, len(s), w):
                tok = s[i:i + w]
                if not tok.strip():
                    continue
                out[flag].append(tok.strip() if kind == "a" else (int(tok) if kind == "i" else float(tok)))
    return out


def residue_of_atoms(top):
    """List of 0-based residue index per atom."""
    natom = top["POINTERS"][0]
    ptr = [p - 1 for p in top["RESIDUE_POINTER"]] + [natom]
    res = []
    for r in range(len(ptr) - 1):
        res += [r] * (ptr[r + 1] - ptr[r])
    return res
