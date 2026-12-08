"""Shared helpers for stage B1 (seed sampling). Standard library only.

RC = d(O3-C4) - d(C1-C6) in Angstrom (README section 1, issue #4).
Atom names follow #4/#10: C1=C2-O3-C4-C5=C6, hydrogens 7..14, solute = residue 1.

Force-constant conventions (both written to windows.json):
    k_amber     : Amber NMR restraint, E = k_amber * (RC - RC0)^2   (sander rk2 = rk3)
    k_harmonic  : E = 0.5 * k_harmonic * (RC - RC0)^2,  k_harmonic = 2 * k_amber
Units: kcal/mol/A^2.
"""

import json
import os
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
    extension = _load_extension(path, rc["umbrella"].get("extension"), centers, k_amber, k_harmonic)
    return {"atoms": atoms, "centers": centers, "k_amber": k_amber, "k_harmonic": k_harmonic,
            "temperature_K": temperature, "extension": extension}


def _load_extension(path, ext, base_centers, k_amber, k_harmonic):
    """Validate the optional umbrella.extension block (#76): extra windows with stable ids
    following the base grid, listed per phase. None when absent. The extension must use the
    base force constants, so one WHAM pools base and extension windows of a phase."""
    if ext is None:
        return None
    where = f"{path}: umbrella.extension"
    try:
        ids = [int(x) for x in ext["window_ids"]]
        centers = [float(x) for x in ext["centers"]]
        phases = {str(ph): [int(x) for x in v] for ph, v in ext["phases"].items()}
        ka, kh = float(ext["k_amber"]), float(ext["k_harmonic"])
    except (KeyError, TypeError, ValueError, AttributeError) as err:
        raise ValueError(f"{where} needs window_ids, centers, phases, k_amber, k_harmonic ({err})") from err
    if len(ids) != len(centers) or not ids:
        raise ValueError(f"{where}: window_ids and centers must be non-empty and of equal length")
    nb = len(base_centers)
    if ids != list(range(nb, nb + len(ids))):
        overlap = sorted(set(ids) & set(range(nb)))
        if overlap:
            raise ValueError(f"{where}: ids {overlap} are already base-grid ids 0..{nb - 1}")
        raise ValueError(f"{where}: window_ids must be unique and contiguous from {nb}, got {ids}")
    if ka != k_amber or kh != k_harmonic:
        raise ValueError(f"{where}: k_amber/k_harmonic ({ka}, {kh}) differ from the base grid ({k_amber}, {k_harmonic})")
    allc = [round(c, 9) for c in base_centers + centers]
    if len(set(allc)) != len(allc):
        raise ValueError(f"{where}: a centre repeats a base or extension centre")
    for ph, pids in phases.items():
        if len(set(pids)) != len(pids) or not set(pids) <= set(ids):
            raise ValueError(f"{where}: phases.{ph} must be unique ids from window_ids")
    return {"window_ids": ids, "centers": centers, "phases": phases}


def phase_windows(rc, phase=None):
    """{window_id: centre} for a phase: all base-grid windows plus the extension windows listed
    for that phase (none for phase None or a phase not listed). Ids are rc.json ids, stable
    across phases; iterate sorted by centre for RC order."""
    out = {i: c for i, c in enumerate(rc["centers"])}
    ext = rc.get("extension")
    if ext and phase is not None:
        cmap = dict(zip(ext["window_ids"], ext["centers"]))
        for i in ext["phases"].get(phase, []):
            out[i] = cmap[i]
    return out


# ----------------------------------------------------------------------------- geometry
def h_topology(symbols, xyz):
    """{H index (1-based): 1-based index of its nearest non-H atom}. Comparing this map with a
    reference structure catches H migration (e.g. H9 from C2 to C6, #81)."""
    heavy = [i for i, s in enumerate(symbols) if s != "H"]
    return {i + 1: min(heavy, key=lambda j: math.dist(xyz[i], xyz[j])) + 1
            for i, s in enumerate(symbols) if s == "H"}


def h_moves(symbols, xyz, ref_topology):
    """List of 'H<i>:<A><a>-><B><b>' for every H whose nearest heavy atom differs from
    ref_topology (empty list: same H topology)."""
    now = h_topology(symbols, xyz)
    return [f"H{h}:{symbols[ref_topology[h] - 1]}{ref_topology[h]}->{symbols[now[h] - 1]}{now[h]}"
            for h in sorted(now) if now[h] != ref_topology[h]]


def rc_value(xyz, atoms):
    """RC from a list of (x, y, z) with 1-based atom indices."""
    def d(a, b):
        p, q = xyz[atoms[a] - 1], xyz[atoms[b] - 1]
        return math.dist(p, q)
    return d("O3", "C4") - d("C1", "C6")


def read_rst7(path):
    """Coordinates (list of (x, y, z) tuples, A) of an Amber restart, ASCII or NetCDF
    (sander's default ntxo=2 output, e.g. a B1 prod.rst7)."""
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic in (b"CDF\x01", b"CDF\x02"):
        from scipy.io import netcdf_file
        with netcdf_file(path, "r", mmap=False) as nc:
            xyz = nc.variables["coordinates"][:].astype(float)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"{path}: unexpected NetCDF coordinates shape {xyz.shape}")
        return [tuple(r) for r in xyz.tolist()]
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


# ----------------------------------------------------------------------------- completion
def _namelist_int(text, key):
    m = re.search(rf"\b{key}\s*=\s*(\d+)", text)
    return int(m.group(1)) if m else None


def expected_prod_frames(window_dir):
    """Number of trajectory frames and RC lines a finished production run writes."""
    with open(os.path.join(window_dir, "prod.in")) as fh:
        txt = fh.read()
    nstlim, ntwx, istep1 = (_namelist_int(txt, k) for k in ("nstlim", "ntwx", "istep1"))
    return nstlim // ntwx, nstlim // istep1


def window_status(window_dir):
    """'complete' only if run_windows.sh marked the production run done, sander reported a
    normal finish, and prod.nc / prod_rc.dat hold the expected number of frames.
    Otherwise a short reason (string starting with 'incomplete:')."""
    def bad(why):
        return f"incomplete: {why}"
    if not os.path.exists(os.path.join(window_dir, "prod.done")):
        return bad("no prod.done marker (production not run or not finished)")
    out = os.path.join(window_dir, "prod.out")
    if not os.path.exists(out):
        return bad("no prod.out")
    with open(out) as fh:
        if "Final Performance Info" not in fh.read():
            return bad("prod.out has no normal-termination block")
    n_frames, n_rc = expected_prod_frames(window_dir)
    rc_path = os.path.join(window_dir, "prod_rc.dat")
    if not os.path.exists(rc_path):
        return bad("no prod_rc.dat")
    with open(rc_path) as fh:
        got_rc = sum(1 for ln in fh if ln.strip())
    if got_rc != n_rc:
        return bad(f"prod_rc.dat has {got_rc} lines, expected {n_rc}")
    nc = os.path.join(window_dir, "prod.nc")
    if not os.path.exists(nc):
        return bad("no prod.nc")
    try:
        from scipy.io import netcdf_file
        with netcdf_file(nc, "r", mmap=False) as f:
            got = f.variables["coordinates"].shape[0]
    except Exception as exc:  # unreadable trajectory
        return bad(f"prod.nc unreadable ({exc})")
    if got != n_frames:
        return bad(f"prod.nc has {got} frames, expected {n_frames}")
    return "complete"
