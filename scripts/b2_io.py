"""Shared helpers for stage B2 (labelling pipeline, proposal #9).

- unit constants (CODATA 2018) and the reference-level string
- a minimal extended-XYZ reader / writer (numpy only, no ASE needed)
- the point-charge sidecar (<name>_pc.npz): CSR layout, plain numeric arrays
- frame-ID validation (frame IDs become directory names)

Units on disk: energies eV, forces eV/A, positions A, point charges e.
Requires numpy only.
"""

import re
import shlex

import numpy as np

HARTREE_TO_EV = 27.211386245988   # CODATA 2018
BOHR_TO_ANG = 0.529177210903      # CODATA 2018
LEVEL = "r2SCAN-3c / ORCA 6.1.0"

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

ELEMENTS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe"
).split()
Z_OF = {s: i for i, s in enumerate(ELEMENTS)}


def check_id(frame_id, what="frame_id"):
    """Frame IDs become directory names, so allow only a safe character set. IDs must also
    not look like a number or boolean: extxyz readers turn an unquoted 007 into the integer 7
    (and 1e5, T, nan into numbers/booleans), so the ID would no longer match its sidecar."""
    if not isinstance(frame_id, str):
        raise ValueError(f"{what} {frame_id!r} was read as a number (extxyz readers drop leading zeros): "
                         "give IDs at least one letter, e.g. 'w007'")
    s = frame_id
    if not SAFE_ID.match(s) or s in (".", ".."):
        raise ValueError(f"unsafe {what} {s!r}: use letters, digits, '_', '-', '.' (max 64)")
    if not isinstance(_parse_value(s), str):
        raise ValueError(f"{what} {s!r} looks like a number or boolean: give IDs at least one letter, "
                         "e.g. 'w007'")
    return s


def check_label(value, what="source_id"):
    """source_id: any non-empty text that is not number- or boolean-like (same reader problem)."""
    if not isinstance(value, str) or not value.strip() or not isinstance(_parse_value(value), str):
        raise ValueError(f"{what} {value!r} is empty or looks like a number/boolean: give IDs at least "
                         "one letter, e.g. 'traj_5'")
    return value


# --------------------------------------------------------------------------- extxyz

def _parse_value(text):
    if text in ("T", "True", "true"):
        return True
    if text in ("F", "False", "false"):
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _parse_comment(line):
    info = {}
    for tok in shlex.split(line):
        if "=" in tok:
            k, v = tok.split("=", 1)
            info[k] = _parse_value(v)
        else:
            info[tok] = True
    return info


def read_extxyz(path):
    """Read frames. Returns a list of dicts: symbols, pos (n,3), arrays {name: (n,k)}, info."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    frames, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        info = _parse_comment(lines[i + 1])
        props = str(info.pop("Properties", "species:S:1:pos:R:3")).split(":")
        cols = [(props[j], props[j + 1], int(props[j + 2])) for j in range(0, len(props), 3)]
        rows = [lines[i + 2 + a].split() for a in range(n)]
        symbols, arrays, c = [], {}, 0
        for name, kind, width in cols:
            block = [r[c:c + width] for r in rows]
            c += width
            if name == "species":
                symbols = [b[0] for b in block]
            elif kind == "R":
                arrays[name] = np.array(block, float)
            elif kind == "I":
                arrays[name] = np.array(block, int)
            else:
                arrays[name] = np.array(block, str)
        pos = arrays.pop("pos")
        frames.append({"symbols": symbols, "pos": pos, "arrays": arrays, "info": info})
        i += 2 + n
    return frames


def _fmt_info(v):
    if isinstance(v, (bool, np.bool_)):
        return "T" if v else "F"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    s = str(v)
    return f'"{s}"' if re.search(r"[\s=\"]", s) else s


def format_float(value):
    """Keep the original ten-decimal spelling whenever it preserves the float."""
    value = float(value)
    fixed = f"{value:.10f}"
    return fixed if float(fixed) == value else repr(value)


def write_extxyz(path, frames):
    """Write frames (same dict layout as read_extxyz). Array columns follow pos."""
    out = []
    for fr in frames:
        n = len(fr["symbols"])
        names = list(fr["arrays"])
        props = "species:S:1:pos:R:3" + "".join(f":{k}:R:{fr['arrays'][k].shape[1]}" for k in names)
        head = f"Properties={props} " + " ".join(f"{k}={_fmt_info(v)}" for k, v in fr["info"].items())
        out += [str(n), head]
        for a in range(n):
            vals = list(fr["pos"][a]) + [x for k in names for x in fr["arrays"][k][a]]
            out.append(f"{fr['symbols'][a]} " + " ".join(map(format_float, vals)))
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


# --------------------------------------------------------------------------- point-charge sidecar

def save_pc(path, frame_ids, charges, positions):
    """CSR layout: charges of frame_ids[k] are q[offset[k]:offset[k+1]]."""
    offset = np.zeros(len(frame_ids) + 1, dtype=np.int64)
    for k, q in enumerate(charges):
        offset[k + 1] = offset[k] + len(q)
    q = np.concatenate([np.asarray(c, float) for c in charges]) if charges else np.zeros(0)
    pos = np.concatenate([np.asarray(p, float).reshape(-1, 3) for p in positions]) if positions \
        else np.zeros((0, 3))
    np.savez(path, frame_id=np.array([str(f) for f in frame_ids]), offset=offset, q=q, pos=pos)


def load_pc(path):
    """Returns {frame_id: (q (m,), pos (m, 3))}. Pickles are never loaded."""
    d = np.load(path, allow_pickle=False)
    ids, off, q, pos = d["frame_id"], d["offset"], d["q"], d["pos"]
    return {str(f): (q[off[k]:off[k + 1]], pos[off[k]:off[k + 1]]) for k, f in enumerate(ids)}
