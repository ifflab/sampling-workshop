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
DEFAULT_CENTERS = [round(-2.0 + 0.1 * i, 4) for i in range(37)]  # -2.0 .. +1.6 A
DEFAULT_K_AMBER = 100.0
AMBER_CHARGE_UNIT = 18.2223  # prmtop CHARGE field = q[e] * 18.2223
THEORY = "DFTB2"
SLKO_SET = "mio-1-1"


# ----------------------------------------------------------------------------- rc.json
def _find_atom_map(obj, path=""):
    """Yield (path, {name: index}) for every dict that holds all RC atom names."""
    if isinstance(obj, dict):
        if all(k in obj for k in RC_ATOMS) and all(isinstance(obj[k], int) for k in RC_ATOMS):
            yield path, {k: obj[k] for k in obj if isinstance(obj[k], int)}
        for k, v in obj.items():
            yield from _find_atom_map(v, f"{path}/{k}")


def _find_number(obj, names):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in names and isinstance(v, (int, float)):
                return float(v)
        for v in obj.values():
            r = _find_number(v, names)
            if r is not None:
                return r
    return None


def _find_list(obj, names):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in names and isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
                return [float(x) for x in v]
        for v in obj.values():
            r = _find_list(v, names)
            if r is not None:
                return r
    return None


def load_rc(path):
    """Read system/rc.json (stage A). Returns dict with 1-based atom indices, the
    window centres and k_amber. Missing centres/k fall back to the #4 defaults."""
    with open(path) as fh:
        rc = json.load(fh)
    maps = list(_find_atom_map(rc))
    if not maps:
        raise ValueError(f"{path}: no object with integer indices for {RC_ATOMS}")
    one = [m for p, m in maps if re.search(r"(1[-_ ]?based|one)", p, re.I)]
    zero = [m for p, m in maps if re.search(r"(0[-_ ]?based|zero)", p, re.I)]
    if one:
        atoms = one[0]
    elif zero:
        atoms = {k: v + 1 for k, v in zero[0].items()}
    else:
        atoms = maps[0][1]
        if min(atoms[k] for k in RC_ATOMS) == 0:
            atoms = {k: v + 1 for k, v in atoms.items()}
    centers = _find_list(rc, {"centers", "centres", "window_centers", "window_centres"}) or DEFAULT_CENTERS
    k_amber = _find_number(rc, {"k_amber", "rk2", "rk", "k_amber_kcal_mol_a2"})
    if k_amber is None:
        k_h = _find_number(rc, {"k_harmonic", "k_harmonic_kcal_mol_a2"})
        k_amber = k_h / 2.0 if k_h is not None else DEFAULT_K_AMBER
    return {"atoms": {k: atoms[k] for k in RC_ATOMS}, "centers": centers, "k_amber": k_amber}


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
