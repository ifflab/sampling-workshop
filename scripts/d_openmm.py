#!/usr/bin/env python3
"""Stage D: OpenMM + Sire/EMLE ML/MM umbrella-sampling runner for water (Proposal #96).

Runs NVT ML/MM umbrella sampling in OpenMM with ``sire.qm.emle`` electrostatic
embedding and Stage C MACE in-vacuo energies/forces, eliminating Amber ``sander``
per-step fork/exec + TCP socket overhead while preserving exact Stage D
Hamiltonian, restraint, point-charge field, and ``d_extract.py`` provenance
compatibility.

Key physics & provenance invariants:
  - NVT only: ``LangevinMiddleIntegrator(T=300 K, gamma=2.0 ps^-1, dt=1 fs)``.
  - Rigid OPC3 water (all 3*N_wat water bonds constrained) and completely flexible
    solute ``:AVE`` (0 QM constraints), matching Amber ``ntc=2, ntf=2, noshakemask=':AVE'``.
  - QM/MM electrostatic embedding via ``sire.qm.emle`` with ``cutoff='12A'`` and
    ``neighbour_list_frequency=0`` (default), which selects MM point charges
    atom-by-atom via Wigner-Seitz minimum image (``min_{j in QM} |r_i - r_j| <= 12.0 A``),
    matching Amber ``sander``'s ``sander_atomwise_12A`` field convention.
  - Exact ``openmm.CustomCompoundBondForce`` restraints:
      1. RC umbrella: ``k_amber * (w0*d(p1,p2) + w1*d(p3,p4) - rc0)^2``
      2. Proposal #65 flat-bottom upper sum wall on ``s = d(O3-C4) + d(C1-C6)``:
         exact Amber C1 piecewise quadratic (``r3 < s <= r4``) + linear (``s > r4``).
  - Exact lossless snapshot capture by intercepting ``_sire_callback`` directly on
    captured steps via OpenMM force-group evaluation, writing ``orc_job.inp``,
    ``inpfile.xyz``, ``ptchrg.xyz``, ``orc_job.engrad``, ``orc_job.pcgrad``, and
    ``meta.json`` under ``snapshots/partNN/step_NNNNNN/`` alongside 3-column
    ``rc_prod_partNN.dat``, Amber NetCDF ``prod_partNN.rst7``, and ``partNN_done.json``
    for seamless ``scripts/d_extract.py`` ingestion.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_prepare  # noqa: E402
import make_stage_e_input  # noqa: E402


# Exact CODATA 2018 unit conversion constants matching b2_io.py / c_emle.py / d_orca_capture.py.
KCAL_TO_KJ = 4.184
AMBER_K_TO_OPENMM = KCAL_TO_KJ * 100.0  # kcal/(mol*A^2) -> kJ/(mol*nm^2) = 418.4
HARTREE_TO_EV = 27.211386245988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
EV_TO_KJ_MOL = 96.48533212331002
HARTREE_TO_KJ_MOL = HARTREE_TO_EV * EV_TO_KJ_MOL  # 2625.4996394798254
BOHR_TO_ANG = 0.529177210903
NM_TO_BOHR = 10.0 / BOHR_TO_ANG
AMBER_VEL_SCALE_A_PER_PS = 20.455  # Amber NetCDF AMBERRESTART velocity scale_factor

_Z_TO_SYMBOL = {
    1: "H",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    15: "P",
    16: "S",
    17: "Cl",
    35: "Br",
    53: "I",
}

_PART_DONE_RE = re.compile(r"^part(\d+)_done\.json$")

# Force groups inside the OpenMM System.
MM_AND_RESTRAINT_FORCE_GROUP = 0
QM_EMLE_FORCE_GROUP = 1


def atomic_number_to_symbol(z: int) -> str:
    z_int = int(z)
    if z_int in _Z_TO_SYMBOL:
        return _Z_TO_SYMBOL[z_int]
    from ase.data import chemical_symbols

    if 0 < z_int < len(chemical_symbols):
        return str(chemical_symbols[z_int])
    raise ValueError(f"Unsupported atomic number: {z_int}")


def sha256_file(path: Path) -> str:
    return d_prepare.sha256_file(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: dict) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def load_rc_grid(rc_json_path: Path, phase: str = "water", windows_spec: str = "base") -> dict:
    """Validate ``rc.json`` and resolve per-phase window indices, centers, and grid mode."""
    rc_info = d_prepare.load_and_validate_rc_json(Path(rc_json_path))
    win_indices, grid_centers, grid_mode = d_prepare.resolve_phase_window_plan(
        windows_spec, rc_info, phase
    )
    return {
        "rc_info": rc_info,
        "window_indices": win_indices,
        "grid_centers": grid_centers,
        "grid_mode": grid_mode,
    }


def compute_rc_and_sum(
    pos_A: np.ndarray,
    iat_1based: Sequence[int],
    rstwt: Sequence[float],
    reactive_bond_iat_1based: Optional[Sequence[int]] = None,
) -> tuple[float, float, float, float]:
    """Compute ``(rc_A, s_A, d_break_A, d_form_A)`` from solute Cartesian coordinates in Angstrom."""
    arr = np.asarray(pos_A, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected coordinate array of shape (N, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite coordinates encountered while computing RC/s")
    i0, i1, i2, i3 = (int(idx) - 1 for idx in iat_1based)
    w0, w1 = float(rstwt[0]), float(rstwt[1])
    d1 = float(np.linalg.norm(arr[i0] - arr[i1]))
    d2 = float(np.linalg.norm(arr[i2] - arr[i3]))
    rc_a = w0 * d1 + w1 * d2

    if reactive_bond_iat_1based is None:
        d_break, d_form = d1, d2
    else:
        b0, b1, b2, b3 = (int(idx) - 1 for idx in reactive_bond_iat_1based)
        d_break = float(np.linalg.norm(arr[b0] - arr[b1]))
        d_form = float(np.linalg.norm(arr[b2] - arr[b3]))
    s_a = d_break + d_form
    return rc_a, s_a, d_break, d_form


def build_rc_umbrella_force(
    iat_1based: Sequence[int],
    rstwt: Sequence[float],
    rc0_A: float,
    k_amber: float,
    *,
    force_group: int = MM_AND_RESTRAINT_FORCE_GROUP,
):
    """Build OpenMM ``CustomCompoundBondForce`` for the 1D umbrella restraint.

    Matches Amber DISANG: ``E = k_amber * (w0 * d(p1, p2) + w1 * d(p3, p4) - rc0)^2``.
    OpenMM units: nm and kJ/mol, with ``k_rc = k_amber * 418.4 kJ/(mol*nm^2)``.
    """
    import openmm

    if len(iat_1based) != 4 or len(rstwt) != 2:
        raise ValueError(f"Invalid RC restraint specification: iat={iat_1based!r}, rstwt={rstwt!r}")
    if not math.isfinite(float(k_amber)) or float(k_amber) < 0.0:
        raise ValueError(f"Invalid k_amber: {k_amber!r}")
    if not math.isfinite(float(rc0_A)):
        raise ValueError(f"Invalid rc0_A: {rc0_A!r}")

    atoms_0based = [int(i) - 1 for i in iat_1based]
    if any(i < 0 for i in atoms_0based):
        raise ValueError(f"1-based atom indices must be >= 1, got {iat_1based!r}")

    force = openmm.CustomCompoundBondForce(
        4,
        "k_rc * (w0 * distance(p1, p2) + w1 * distance(p3, p4) - rc0)^2",
    )
    force.setName("RCUmbrellaForce")
    force.setUsesPeriodicBoundaryConditions(False)
    force.addPerBondParameter("k_rc")
    force.addPerBondParameter("w0")
    force.addPerBondParameter("w1")
    force.addPerBondParameter("rc0")
    force.addBond(
        atoms_0based,
        [float(k_amber) * AMBER_K_TO_OPENMM, float(rstwt[0]), float(rstwt[1]), float(rc0_A) * 0.1],
    )
    force.setForceGroup(int(force_group))
    return force


def build_sum_wall_force(
    reactive_bond_iat_1based: Sequence[int],
    r3_A: float,
    r4_A: float,
    k_amber: float,
    *,
    force_group: int = MM_AND_RESTRAINT_FORCE_GROUP,
):
    """Build OpenMM ``CustomCompoundBondForce`` for Proposal #65 flat-bottom upper wall.

    Exact Amber DISANG ``rstwt=1.0,1.0``, ``r1=0, r2=0, rk2=0, rk3=k_amber`` on
    ``s = d(p1, p2) + d(p3, p4)``:
      - ``s <= r3``: ``E = 0``
      - ``r3 < s <= r4``: ``E = k_amber * (s - r3)^2``
      - ``s > r4``: ``E = k_amber * w * (2 * (s - r3) - w)`` (C1 linear tail, ``w = r4 - r3``)
    """
    import openmm

    if len(reactive_bond_iat_1based) != 4:
        raise ValueError(f"reactive_bond_iat_1based must have 4 indices, got {reactive_bond_iat_1based!r}")
    r3_f = float(r3_A)
    r4_f = float(r4_A)
    k_f = float(k_amber)
    if not (math.isfinite(r3_f) and math.isfinite(r4_f) and math.isfinite(k_f)):
        raise ValueError(f"Non-finite sum-wall parameters: r3={r3_A!r}, r4={r4_A!r}, k={k_amber!r}")
    if r3_f <= 0.0 or r4_f < r3_f or k_f < 0.0:
        raise ValueError(f"Invalid sum-wall bounds/k: r3={r3_f}, r4={r4_f}, k={k_f}")

    atoms_0based = [int(i) - 1 for i in reactive_bond_iat_1based]
    if any(i < 0 for i in atoms_0based):
        raise ValueError(f"1-based atom indices must be >= 1, got {reactive_bond_iat_1based!r}")

    if r4_f > r3_f:
        expr = (
            "step(s - r3) * ("
            "step(r4 - s) * k_w * (s - r3)^2 + "
            "(1 - step(r4 - s)) * k_w * w * (2 * (s - r3) - w)"
            "); "
            "s = distance(p1, p2) + distance(p3, p4); "
            "w = r4 - r3"
        )
        params = [k_f * AMBER_K_TO_OPENMM, r3_f * 0.1, r4_f * 0.1]
        param_names = ("k_w", "r3", "r4")
    else:
        expr = "step(s - r3) * k_w * (s - r3)^2; s = distance(p1, p2) + distance(p3, p4)"
        params = [k_f * AMBER_K_TO_OPENMM, r3_f * 0.1]
        param_names = ("k_w", "r3")

    force = openmm.CustomCompoundBondForce(4, expr)
    force.setName("SumUpperWallForce")
    force.setUsesPeriodicBoundaryConditions(False)
    for pname in param_names:
        force.addPerBondParameter(pname)
    force.addBond(atoms_0based, params)
    force.setForceGroup(int(force_group))
    return force


PHI_ATOMS_1BASED = (1, 2, 3, 4)  # C1-C2-O3-C4 (system/rc.json atom order); #157 planar/chair torsion


def compute_phi_deg(pos_A: np.ndarray, atoms_1based: Sequence[int] = PHI_ATOMS_1BASED) -> float:
    """Dihedral angle in degrees (-180, 180] for 1-based atoms, same convention as OpenMM ``theta``."""
    p = np.asarray(pos_A, dtype=np.float64)[[int(i) - 1 for i in atoms_1based]]
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def build_phi_restraint_force(
    phi0_deg: float,
    k_kcal_per_deg2: float,
    atoms_1based: Sequence[int] = PHI_ATOMS_1BASED,
    *,
    force_group: int = MM_AND_RESTRAINT_FORCE_GROUP,
):
    """Build OpenMM ``CustomTorsionForce`` for the #157 harmonic torsion restraint.

    ``E = k * dphi^2`` with ``dphi`` the periodic difference ``phi - phi0`` wrapped to [-180, 180) deg;
    ``k`` in kcal/(mol*deg^2), converted to kJ/(mol*rad^2).
    """
    import openmm

    phi0_f, k_f = float(phi0_deg), float(k_kcal_per_deg2)
    if not (math.isfinite(phi0_f) and math.isfinite(k_f)) or k_f < 0.0:
        raise ValueError(f"Invalid phi restraint: phi0={phi0_deg!r}, k={k_kcal_per_deg2!r}")
    atoms_0based = [int(i) - 1 for i in atoms_1based]
    if len(atoms_0based) != 4 or any(i < 0 for i in atoms_0based):
        raise ValueError(f"phi restraint needs 4 1-based atom indices, got {atoms_1based!r}")
    force = openmm.CustomTorsionForce(
        "k_phi * d^2; d = dt - 2*pi*floor((dt + pi) / (2*pi)); dt = theta - theta0; pi = 3.141592653589793"
    )
    force.setName("PhiTorsionRestraintForce")
    force.addPerTorsionParameter("k_phi")
    force.addPerTorsionParameter("theta0")
    force.addTorsion(*atoms_0based, [k_f * (180.0 / math.pi) ** 2 * KCAL_TO_KJ, math.radians(phi0_f)])
    force.setForceGroup(int(force_group))
    return force


def box_vectors_nm_to_lengths_angles(box_vectors_nm) -> tuple[np.ndarray, np.ndarray]:
    """Convert OpenMM periodic box vectors (3x3 nm) to Amber ``(cell_lengths_A, cell_angles_deg)``."""
    vecs_A = np.asarray(
        [[float(c) * 10.0 for c in v] for v in box_vectors_nm],
        dtype=np.float64,
    )
    if vecs_A.shape != (3, 3):
        raise ValueError(f"Expected 3x3 periodic box vectors, got {vecs_A.shape}")
    va, vb, vc = vecs_A[0], vecs_A[1], vecs_A[2]
    la = float(np.linalg.norm(va))
    lb = float(np.linalg.norm(vb))
    lc = float(np.linalg.norm(vc))
    if min(la, lb, lc) <= 0.0:
        raise ValueError(f"Degenerate periodic box vectors: lengths={(la, lb, lc)}")
    alpha = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(vb, vc) / (lb * lc))))))
    beta = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(va, vc) / (la * lc))))))
    gamma = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(va, vb) / (la * lb))))))
    return np.array([la, lb, lc], dtype=np.float64), np.array([alpha, beta, gamma], dtype=np.float64)


def read_amber_rst7(path: Path) -> dict:
    """Read coordinates (A), optional velocities (A/ps), optional box, and time (ps) from Amber .rst7."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty Amber restart file: {path}")

    if d_prepare.is_netcdf_rst7(path):
        from scipy.io import netcdf_file

        with netcdf_file(str(path), "r", mmap=False) as nc:
            if "coordinates" not in nc.variables:
                raise ValueError(f"{path}: NetCDF restart missing 'coordinates'")
            coords_A = np.asarray(nc.variables["coordinates"][:], dtype=np.float64)
            vel_A_ps = None
            if "velocities" in nc.variables:
                v_var = nc.variables["velocities"]
                scale = float(getattr(v_var, "scale_factor", AMBER_VEL_SCALE_A_PER_PS))
                vel_A_ps = np.asarray(v_var[:], dtype=np.float64) * scale
            box = None
            if "cell_lengths" in nc.variables and "cell_angles" in nc.variables:
                lengths = np.asarray(nc.variables["cell_lengths"][:], dtype=np.float64)
                angles = np.asarray(nc.variables["cell_angles"][:], dtype=np.float64)
                box = (lengths, angles)
            time_ps = 0.0
            if "time" in nc.variables:
                t_val = np.asarray(nc.variables["time"].data, dtype=np.float64).reshape(-1)
                if t_val.size > 0 and math.isfinite(float(t_val[0])):
                    time_ps = float(t_val[0])
        if not np.all(np.isfinite(coords_A)):
            raise ValueError(f"{path}: non-finite coordinates in NetCDF restart")
        if vel_A_ps is not None and not np.all(np.isfinite(vel_A_ps)):
            raise ValueError(f"{path}: non-finite velocities in NetCDF restart")
        return {"coords_A": coords_A, "velocities_A_ps": vel_A_ps, "box": box, "time_ps": time_ps}

    lines = path.read_text(encoding="utf-8").splitlines()
    while len(lines) > 2 and not lines[-1].strip():
        lines.pop()
    if len(lines) < 3:
        raise ValueError(f"{path}: truncated ASCII restart")
    header_toks = lines[1].split()
    natoms = int(header_toks[0])
    time_ps = float(header_toks[1]) if len(header_toks) >= 2 else 0.0
    coord_lines = (natoms + 1) // 2
    vals = []
    for line in lines[2 : 2 + coord_lines]:
        vals.extend(d_prepare._parse_ascii_rst7_floats(line))
    coords_A = np.asarray(vals[: 3 * natoms], dtype=np.float64).reshape(natoms, 3)

    vel_A_ps = None
    next_line = 2 + coord_lines
    if len(lines) >= 2 + 2 * coord_lines:
        vvals = []
        for line in lines[next_line : next_line + coord_lines]:
            vvals.extend(d_prepare._parse_ascii_rst7_floats(line))
        vel_A_ps = np.asarray(vvals[: 3 * natoms], dtype=np.float64).reshape(natoms, 3) * AMBER_VEL_SCALE_A_PER_PS
        next_line += coord_lines

    box = None
    if len(lines) > next_line:
        bvals = d_prepare._parse_ascii_rst7_floats(lines[next_line])
        if len(bvals) >= 6:
            box = (np.asarray(bvals[:3], dtype=np.float64), np.asarray(bvals[3:6], dtype=np.float64))

    if not np.all(np.isfinite(coords_A)):
        raise ValueError(f"{path}: non-finite coordinates in ASCII restart")
    if vel_A_ps is not None and not np.all(np.isfinite(vel_A_ps)):
        raise ValueError(f"{path}: non-finite velocities in ASCII restart")
    return {"coords_A": coords_A, "velocities_A_ps": vel_A_ps, "box": box, "time_ps": time_ps}


def write_amber_netcdf_rst7(
    path: Path,
    coords_A: np.ndarray,
    velocities_A_ps: Optional[np.ndarray] = None,
    box_lengths_angles: Optional[tuple[np.ndarray, np.ndarray]] = None,
    time_ps: float = 0.0,
    title: str = "AVE",
) -> None:
    """Atomically write an Amber NetCDF ``AMBERRESTART 1.0`` ``.rst7`` restart file."""
    from scipy.io import netcdf_file

    coords = np.asarray(coords_A, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] == 0:
        raise ValueError(f"Invalid coordinate shape for NetCDF restart: {coords.shape}")
    if not np.all(np.isfinite(coords)):
        raise ValueError("Refusing to write non-finite coordinates to NetCDF restart")
    natoms = int(coords.shape[0])

    vel = None
    if velocities_A_ps is not None:
        vel = np.asarray(velocities_A_ps, dtype=np.float64)
        if vel.shape != (natoms, 3):
            raise ValueError(f"Velocity shape {vel.shape} != coordinate shape {(natoms, 3)}")
        if not np.all(np.isfinite(vel)):
            raise ValueError("Refusing to write non-finite velocities to NetCDF restart")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with netcdf_file(str(tmp), "w", version=2) as nc:
            nc.title = title
            nc.application = "AMBER"
            nc.program = "openmm_sire_emle"
            nc.programVersion = "1.0"
            nc.Conventions = "AMBERRESTART"
            nc.ConventionVersion = "1.0"

            nc.createDimension("spatial", 3)
            nc.createDimension("atom", natoms)

            v_time = nc.createVariable("time", "d", ())
            v_time.units = "picosecond"
            v_time.data[()] = float(time_ps)

            v_sp = nc.createVariable("spatial", "c", ("spatial",))
            v_sp[:] = np.array(list("xyz"), dtype="S1")

            v_coord = nc.createVariable("coordinates", "d", ("atom", "spatial"))
            v_coord.units = "angstrom"
            v_coord[:] = coords

            if vel is not None:
                v_vel = nc.createVariable("velocities", "d", ("atom", "spatial"))
                v_vel.units = "angstrom/picosecond"
                v_vel.scale_factor = float(AMBER_VEL_SCALE_A_PER_PS)
                v_vel[:] = vel / float(AMBER_VEL_SCALE_A_PER_PS)

            if box_lengths_angles is not None:
                lengths, angles = box_lengths_angles
                lengths_arr = np.asarray(lengths, dtype=np.float64).reshape(3)
                angles_arr = np.asarray(angles, dtype=np.float64).reshape(3)
                if not (np.all(np.isfinite(lengths_arr)) and np.all(np.isfinite(angles_arr))):
                    raise ValueError("Refusing to write non-finite box parameters to NetCDF restart")
                nc.createDimension("cell_spatial", 3)
                nc.createDimension("label", 5)
                nc.createDimension("cell_angular", 3)

                v_cs = nc.createVariable("cell_spatial", "c", ("cell_spatial",))
                v_cs[:] = np.array(list("abc"), dtype="S1")

                v_ca = nc.createVariable("cell_angular", "c", ("cell_angular", "label"))
                ca_arr = np.zeros((3, 5), dtype="S1")
                for row_i, lbl in enumerate((b"alpha", b"beta ", b"gamma")):
                    for col_i, ch in enumerate(lbl):
                        ca_arr[row_i, col_i] = bytes([ch])
                v_ca[:] = ca_arr

                v_cl = nc.createVariable("cell_lengths", "d", ("cell_spatial",))
                v_cl.units = "angstrom"
                v_cl[:] = lengths_arr

                v_cang = nc.createVariable("cell_angles", "d", ("cell_angular",))
                v_cang.units = "degree"
                v_cang[:] = angles_arr

        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def write_dumpave_file(path: Path, rows: Sequence[tuple], include_sum: bool = True) -> None:
    """Atomically write Amber-compatible DUMPAVE file (3-col ``step rc s`` or 2-col ``step rc``)."""
    lines = []
    if include_sum:
        for step, rc_val, s_val in rows:
            lines.append(f"{int(step):10d} {float(rc_val):12.6f} {float(s_val):12.6f}\n")
    else:
        for row in rows:
            lines.append(f"{int(row[0]):10d} {float(row[1]):12.6f}\n")
    _atomic_write_text(Path(path), "".join(lines))


def format_orca_engrad(
    atomic_numbers: Sequence[int],
    xyz_qm_A: np.ndarray,
    e_tot_Eh: float,
    grad_qm_Eh_bohr: np.ndarray,
) -> str:
    """Format an ORCA ``.engrad`` file compatible with ``d_extract._read_engrad_energy``."""
    z_arr = [int(z) for z in atomic_numbers]
    pos = np.asarray(xyz_qm_A, dtype=np.float64)
    grad = np.asarray(grad_qm_Eh_bohr, dtype=np.float64)
    n = len(z_arr)
    if pos.shape != (n, 3) or grad.shape != (n, 3):
        raise ValueError(f"Shape mismatch in engrad: n={n}, pos={pos.shape}, grad={grad.shape}")
    if not (math.isfinite(float(e_tot_Eh)) and np.all(np.isfinite(pos)) and np.all(np.isfinite(grad))):
        raise ValueError("Refusing to write non-finite energy/coordinates/gradients to orc_job.engrad")

    lines = [
        "#",
        "# Number of atoms",
        "#",
        f" {n}",
        "#",
        "# The current total energy in Eh",
        "#",
        f"   {float(e_tot_Eh):.12f}",
        "#",
        "# The current gradient in Eh/bohr",
        "#",
    ]
    for g in grad.reshape(-1):
        lines.append(f"   {float(g):16.12f}")
    lines.extend(
        [
            "#",
            "# The atomic numbers and current coordinates in Bohr",
            "#",
        ]
    )
    pos_bohr = pos / BOHR_TO_ANG
    for z, (x, y, zc) in zip(z_arr, pos_bohr):
        lines.append(f" {z:3d}   {x:16.10f}   {y:16.10f}   {zc:16.10f}")
    return "\n".join(lines) + "\n"


def write_snapshot_dir(
    part_snap_dir: Path,
    *,
    local_step: int,
    md_step: int,
    part: int,
    dt_ps: float,
    atomic_numbers: Sequence[int],
    xyz_qm_A: np.ndarray,
    charges_mm: Optional[np.ndarray],
    xyz_mm_A: Optional[np.ndarray],
    e_tot_Eh: float,
    grad_qm_Eh_bohr: np.ndarray,
    grad_mm_Eh_bohr: Optional[np.ndarray] = None,
    e_vac_Eh: Optional[float] = None,
    e_emb_Eh: Optional[float] = None,
    phase: str = "water",
    qm_charge: int = 0,
    qm_multiplicity: int = 1,
) -> Path:
    """Atomically write a lossless Stage D snapshot directory compatible with ``d_extract.py``."""
    z_list = [int(z) for z in atomic_numbers]
    symbols = [atomic_number_to_symbol(z) for z in z_list]
    qm_pos = np.asarray(xyz_qm_A, dtype=np.float64)
    grad_qm = np.asarray(grad_qm_Eh_bohr, dtype=np.float64)
    if not (math.isfinite(float(e_tot_Eh)) and np.all(np.isfinite(qm_pos)) and np.all(np.isfinite(grad_qm))):
        raise ValueError(f"Non-finite QM snapshot data at md_step={md_step}")

    n_mm = 0
    q_arr = None
    mm_pos = None
    if phase == "water":
        if charges_mm is None or xyz_mm_A is None:
            raise ValueError(f"Water snapshot at md_step={md_step} requires charges_mm and xyz_mm_A")
        q_arr = np.asarray(charges_mm, dtype=np.float64).reshape(-1)
        mm_pos = np.asarray(xyz_mm_A, dtype=np.float64).reshape(-1, 3)
        if len(q_arr) != len(mm_pos) or len(q_arr) == 0:
            raise ValueError(f"Invalid water MM point charges at md_step={md_step}: len(q)={len(q_arr)}, pos={mm_pos.shape}")
        if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(mm_pos))):
            raise ValueError(f"Non-finite water MM point charges/positions at md_step={md_step}")
        n_mm = int(len(q_arr))

    part_snap_dir = Path(part_snap_dir)
    part_snap_dir.mkdir(parents=True, exist_ok=True)
    step_dir = part_snap_dir / f"step_{int(md_step):06d}"
    tmp_dir = part_snap_dir / f"step_{int(md_step):06d}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        captured_files = []

        # 1. orc_job.inp
        inp_lines = ["! EnGrad"]
        if phase == "water":
            inp_lines.append('%pointcharges "ptchrg.xyz"')
        inp_lines.append(f"* xyzfile {int(qm_charge)} {int(qm_multiplicity)} inpfile.xyz")
        (tmp_dir / "orc_job.inp").write_text("\n".join(inp_lines) + "\n", encoding="utf-8")
        captured_files.append("orc_job.inp")

        # 2. inpfile.xyz
        xyz_lines = [f"{len(symbols)}", f"Stage D OpenMM+Sire step={int(md_step)}"]
        for sym, (x, y, zc) in zip(symbols, qm_pos):
            xyz_lines.append(f"{sym:<2s} {x:18.12f} {y:18.12f} {zc:18.12f}")
        (tmp_dir / "inpfile.xyz").write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")
        captured_files.append("inpfile.xyz")

        # 3. ptchrg.xyz (water)
        if phase == "water" and q_arr is not None and mm_pos is not None:
            pc_lines = [f"{n_mm}", ""]
            for qv, (x, y, zc) in zip(q_arr, mm_pos):
                pc_lines.append(f"{qv:16.10f} {x:18.12f} {y:18.12f} {zc:18.12f}")
            (tmp_dir / "ptchrg.xyz").write_text("\n".join(pc_lines) + "\n", encoding="utf-8")
            captured_files.append("ptchrg.xyz")

        # 4. orc_job.engrad
        (tmp_dir / "orc_job.engrad").write_text(
            format_orca_engrad(z_list, qm_pos, float(e_tot_Eh), grad_qm),
            encoding="utf-8",
        )
        captured_files.append("orc_job.engrad")

        # 5. orc_job.pcgrad (water, optional)
        if phase == "water" and grad_mm_Eh_bohr is not None:
            gmm = np.asarray(grad_mm_Eh_bohr, dtype=np.float64).reshape(-1, 3)
            if len(gmm) == n_mm and np.all(np.isfinite(gmm)):
                pcg_lines = [f"{n_mm}"]
                for gx, gy, gz in gmm:
                    pcg_lines.append(f"{gx:18.12f} {gy:18.12f} {gz:18.12f}")
                (tmp_dir / "orc_job.pcgrad").write_text("\n".join(pcg_lines) + "\n", encoding="utf-8")
                captured_files.append("orc_job.pcgrad")

        # 6. meta.json
        meta = {
            "status": "ok",
            "engine": "openmm_sire_emle",
            "local_step": int(local_step),
            "md_step": int(md_step),
            "time_ps": round(float(md_step) * float(dt_ps), 9),
            "part": int(part),
            "n_mm_sites": int(n_mm),
            "server_energy_Eh": float(e_tot_Eh),
            **({"e_vac_Eh": float(e_vac_Eh)} if e_vac_Eh is not None else {}),
            **({"e_emb_Eh": float(e_emb_Eh)} if e_emb_Eh is not None else {}),
            "files": captured_files,
        }
        (tmp_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if step_dir.exists():
            shutil.rmtree(step_dir)
        os.replace(tmp_dir, step_dir)
        return step_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _allow_e3nn_safe_globals() -> None:
    """Allowlist ``slice`` for PyTorch >= 2.6 ``weights_only=True`` when importing ``e3nn==0.4.4``."""
    import torch

    if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([slice])


def load_mace_module(mace_model_path: Path, device: str = "cuda"):
    """Load Stage C MACE module strictly honoring ``c_mace_weights.py`` for JSON weight packages.

    Returns ``(module, info_dict)`` where ``info_dict`` carries verified SHA-256 digests.
    """
    _allow_e3nn_safe_globals()
    import torch

    path = Path(mace_model_path)
    if not path.is_file():
        raise FileNotFoundError(f"MACE model not found: {path}")

    mace_sha = sha256_file(path)
    weights_sha = None
    if path.suffix.lower() == ".json":
        import c_mace_weights

        desc = c_mace_weights.verify_descriptor(path)
        weights_sha = desc["weights"]["sha256"]
        model = c_mace_weights.load_model(path)
    else:
        model = torch.load(str(path), map_location="cpu", weights_only=False)

    dev = torch.device(device)
    model = model.to(dev).eval()
    return model, {
        "mace_model_sha256": mace_sha,
        "mace_weights_sha256": weights_sha,
        "format": "stage_c_json" if path.suffix.lower() == ".json" else "torch_model",
    }


def _resolve_emle_param_path(emle_model_arg: Optional[str], emle_module=None) -> tuple[str, Optional[str]]:
    """Return ``(label, sha256)`` for the active EMLE parameter file."""
    if emle_model_arg:
        p = Path(emle_model_arg)
        if not p.is_file():
            raise FileNotFoundError(f"Custom EMLE model file not found: {p}")
        return d_prepare._portable_label(str(p)), sha256_file(p)
    if emle_module is not None:
        default_attr = getattr(emle_module, "_default_model", None)
        if default_attr:
            p = Path(default_attr)
            if p.is_file():
                return "default:emle_qm7_aev.mat", sha256_file(p)
    info = d_prepare._resolve_emle_model_info(None)
    return info["name"], info["sha256"]


def make_sire_emle_calculator(
    *,
    mace_module=None,
    external_vacuum_fn: Optional[Callable] = None,
    device: str = "cuda",
    emle_device: Optional[str] = None,
    emle_model: Optional[str] = None,
    method: str = "electrostatic",
    alpha_mode: str = "species",
    qm_charge: int = 0,
    use_interaction_energy: bool = True,
    mace_dtype: str = "float32",
):
    """Create a ``sire.qm.emle``-compatible ``EMLECalculator`` subclass with direct GPU MACE + capture.

    Notes:
      - Passes ``atomic_numbers=None`` to ``EMLECalculator`` to avoid the upstream
        EMLE ``SpeciesConverter`` duplicate-species bug that corrupts AEV features.
      - Uses ``interaction_energy`` (elemental offsets excluded) by default for water,
        matching ``d_orca_capture.mace_water_vacuum_backend`` and native ``MACEEMLE``.
      - Exposes ``arm_capture()`` / ``pop_capture()`` to record the exact
        ``(atomic_numbers, charges_mm, xyz_qm, xyz_mm, e_vac_eh, e_emb_eh, e_tot_eh,
        grad_qm_eh_bohr, grad_mm_eh_bohr)`` evaluated inside ``_sire_callback``.
    """
    os.environ.setdefault("EMLE_NO_RESOURCE_CHECK", "1")
    _allow_e3nn_safe_globals()
    import torch
    from emle.calculator import EMLECalculator

    if (mace_module is None) == (external_vacuum_fn is None):
        raise ValueError("Provide exactly one of mace_module or external_vacuum_fn")

    emle_dev_str = str(emle_device or device)
    mace_dev = torch.device(device)
    torch_mace_dtype = torch.float32 if mace_dtype == "float32" else torch.float64

    class OpenMMDirectEMLECalculator(EMLECalculator):
        def __init__(self):
            super().__init__(
                model=emle_model,
                method=method,
                alpha_mode=alpha_mode,
                atomic_numbers=None,  # Keep None so EMLE uses its trained species table.
                qm_charge=int(qm_charge),
                backend=None,
                device=emle_dev_str,
            )
            self._mace_mod = mace_module.to(mace_dev, dtype=torch_mace_dtype).eval() if mace_module is not None else None
            self._mace_dev = mace_dev
            self._mace_dtype = torch_mace_dtype
            self._ext_vac_fn = external_vacuum_fn
            self._use_interaction_energy = bool(use_interaction_energy)
            self._qm_charge = int(qm_charge)
            self._emle_dtype = self._emle._emle_base._q_core.dtype

            # Cached static graph tensors for fixed QM atomic_numbers.
            self._cached_z_key = None
            self._z_tensor_emle = None
            self._node_attrs = None
            self._ptr = None
            self._batch = None
            self._cell = None
            self._pbc = None
            self._r_max_sq = None
            self._z_table = None
            if self._mace_mod is not None:
                self._z_table = [int(z) for z in self._mace_mod.atomic_numbers.detach().cpu().tolist()]
                self._r_max_sq = float(self._mace_mod.r_max.detach().cpu().item()) ** 2

            self._capture_armed = False
            self._last_capture = None
            self.n_calls = 0
            self.t_vac_s = 0.0
            self.t_emle_s = 0.0

        def arm_capture(self) -> None:
            self._capture_armed = True
            self._last_capture = None

        def pop_capture(self) -> Optional[dict]:
            cap = self._last_capture
            self._last_capture = None
            self._capture_armed = False
            return cap

        def _ensure_static_tensors(self, z_arr: np.ndarray) -> None:
            key = tuple(int(z) for z in z_arr.tolist())
            if key == self._cached_z_key:
                return
            self._cached_z_key = key
            self._z_tensor_emle = torch.tensor(key, dtype=torch.int64, device=self._device)
            if self._mace_mod is not None:
                n = len(key)
                one_hot = np.zeros((n, len(self._z_table)), dtype=np.float32)
                for i, z in enumerate(key):
                    one_hot[i, self._z_table.index(z)] = 1.0
                self._node_attrs = torch.tensor(one_hot, dtype=self._mace_dtype, device=self._mace_dev)
                self._ptr = torch.tensor([0, n], dtype=torch.long, device=self._mace_dev)
                self._batch = torch.zeros(n, dtype=torch.long, device=self._mace_dev)
                self._cell = torch.zeros((3, 3), dtype=self._mace_dtype, device=self._mace_dev)
                self._pbc = torch.tensor([False, False, False], dtype=torch.bool, device=self._mace_dev)

        def _eval_vacuum(self, z_arr: np.ndarray, xyz_qm_np: np.ndarray) -> tuple[float, np.ndarray]:
            if self._ext_vac_fn is not None:
                e_vac_eh, grad_vac_eh_bohr = self._ext_vac_fn(z_arr, xyz_qm_np)
                return float(e_vac_eh), np.asarray(grad_vac_eh_bohr, dtype=np.float64)

            xyz_t = torch.tensor(xyz_qm_np, dtype=self._mace_dtype, device=self._mace_dev, requires_grad=True)
            diff = xyz_t.unsqueeze(0) - xyz_t.unsqueeze(1)
            dist_sq = (diff * diff).sum(dim=-1)
            mask = (dist_sq > 0.0) & (dist_sq <= self._r_max_sq)
            edge_index = mask.nonzero(as_tuple=False).t().contiguous()
            shifts = torch.zeros((edge_index.shape[1], 3), dtype=self._mace_dtype, device=self._mace_dev)
            batch_dict = {
                "positions": xyz_t,
                "node_attrs": self._node_attrs,
                "edge_index": edge_index,
                "shifts": shifts,
                "unit_shifts": shifts,
                "batch": self._batch,
                "ptr": self._ptr,
                "cell": self._cell,
                "pbc": self._pbc,
            }
            out = self._mace_mod(batch_dict, compute_force=True)
            key_e = "interaction_energy" if self._use_interaction_energy else "energy"
            e_ev = float(out[key_e][0].detach().cpu().item())
            f_ev_a = out["forces"].detach().cpu().numpy().astype(np.float64)
            e_eh = e_ev * EV_TO_HARTREE
            grad_eh_bohr = -f_ev_a * (BOHR_TO_ANG * EV_TO_HARTREE)
            return e_eh, grad_eh_bohr

        def _sire_callback(self, atomic_numbers, charges_mm, xyz_qm, xyz_mm, idx_mm=None):
            z_arr = np.asarray(atomic_numbers, dtype=np.int64)
            xyz_qm_np = np.asarray(xyz_qm, dtype=np.float64)
            q_mm_np = np.asarray(charges_mm, dtype=np.float64)
            xyz_mm_np = np.asarray(xyz_mm, dtype=np.float64).reshape(-1, 3)

            self._ensure_static_tensors(z_arr)

            t0 = time.perf_counter()
            e_vac_eh, grad_vac_eh_bohr = self._eval_vacuum(z_arr, xyz_qm_np)
            t1 = time.perf_counter()

            n_mm = len(q_mm_np)
            if n_mm > 0:
                xyz_qm_e = torch.tensor(xyz_qm_np, dtype=self._emle_dtype, device=self._device, requires_grad=True)
                xyz_mm_e = torch.tensor(xyz_mm_np, dtype=self._emle_dtype, device=self._device, requires_grad=True)
                q_mm_e = torch.tensor(q_mm_np, dtype=self._emle_dtype, device=self._device)
                e_emb_t = self._emle(self._z_tensor_emle, q_mm_e, xyz_qm_e, xyz_mm_e, qm_charge=self._qm_charge)
                de_dqm, de_dmm = torch.autograd.grad(e_emb_t.sum(), (xyz_qm_e, xyz_mm_e))
                e_emb_eh = float(e_emb_t.sum().detach().cpu().item())
                grad_qm_eh_bohr = grad_vac_eh_bohr + de_dqm.detach().cpu().numpy().astype(np.float64) * BOHR_TO_ANG
                grad_mm_eh_bohr = de_dmm.detach().cpu().numpy().astype(np.float64) * BOHR_TO_ANG
            else:
                e_emb_eh = 0.0
                grad_qm_eh_bohr = grad_vac_eh_bohr
                grad_mm_eh_bohr = np.zeros((0, 3), dtype=np.float64)

            e_tot_eh = e_vac_eh + e_emb_eh
            t2 = time.perf_counter()

            self.t_vac_s += t1 - t0
            self.t_emle_s += t2 - t1
            self.n_calls += 1

            if self._capture_armed:
                self._last_capture = {
                    "atomic_numbers": z_arr.copy(),
                    "charges_mm": q_mm_np.copy(),
                    "xyz_qm_A": xyz_qm_np.copy(),
                    "xyz_mm_A": xyz_mm_np.copy(),
                    "idx_mm": None if idx_mm is None else np.asarray(idx_mm, dtype=np.int64).copy(),
                    "e_vac_Eh": float(e_vac_eh),
                    "e_emb_Eh": float(e_emb_eh),
                    "e_tot_Eh": float(e_tot_eh),
                    "grad_qm_Eh_bohr": grad_qm_eh_bohr.copy(),
                    "grad_mm_Eh_bohr": grad_mm_eh_bohr.copy(),
                }
                self._capture_armed = False

            return (
                float(e_tot_eh * HARTREE_TO_KJ_MOL),
                (-grad_qm_eh_bohr * HARTREE_TO_KJ_MOL * NM_TO_BOHR).tolist(),
                (-grad_mm_eh_bohr * HARTREE_TO_KJ_MOL * NM_TO_BOHR).tolist(),
            )

    return OpenMMDirectEMLECalculator()


def load_external_vacuum_callback(spec: str) -> Callable:
    """Import ``module.function`` external vacuum callback accepting ``(atomic_numbers, xyz_qm_A)`` or ASE Atoms."""
    if "." not in spec:
        raise ValueError(f"--external-backend must be 'module.function', got {spec!r}")
    mod_name, fn_name = spec.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    import inspect

    sig = inspect.signature(fn)
    if len(sig.parameters) == 1:
        from ase import Atoms

        def _ase_wrapper(z_arr: np.ndarray, xyz_qm_A: np.ndarray):
            atoms = Atoms(numbers=z_arr.tolist(), positions=xyz_qm_A)
            return fn(atoms)

        return _ase_wrapper
    return fn


def build_openmm_water_context(
    *,
    prmtop_path: Path,
    init_rst7_path: Path,
    calc,
    rc_info: dict,
    rc0_A: float,
    sum_wall_enabled: bool = True,
    sum_wall_r3_A: Optional[float] = None,
    sum_wall_r4_A: Optional[float] = None,
    sum_wall_k_amber: float = d_prepare.DEFAULT_SUM_WALL_K_AMBER,
    phi_restraint: Optional[Sequence[float]] = None,
    dt_ps: float = 0.001,
    gamma_ln_ps_inv: float = 2.0,
    cut_A: float = 10.0,
    qmcut_A: float = 12.0,
    neighbour_list_frequency: int = 0,
    redistribute_charge: bool = True,
    openmm_platform: str = "CUDA",
    seed: int = 2026,
    use_seed_velocities: bool = True,
    phase: str = "water",
):
    """Build an OpenMM ``Context`` + ``LangevinMiddleIntegrator`` backed by ``sire.qm.emle``.

    ``phase="gas"``: solute-only vacuum system (NoCutoff, no box, no MM particles).

    Verifies:
      - 0 constraints on solute QM atoms (flexible ``:AVE``)
      - 3 * N_waters constraints on rigid OPC3 waters
      - ``QMForce`` isolated in ``QM_EMLE_FORCE_GROUP`` (group 1) for exact capture
      - RC umbrella and optional Proposal #65 upper sum wall added in group 0
    """
    import openmm
    from openmm import unit
    import sire as sr

    residue_name = rc_info["residue_name"]
    n_solute = int(rc_info["n_solute_atoms"])
    temperature_k = float(rc_info["temperature_K"])

    mols = sr.load(str(prmtop_path), str(init_rst7_path))
    mols_qm, engine = sr.qm.emle(
        mols,
        f"resname {residue_name}",
        calc,
        cutoff=f"{float(qmcut_A):g}A",
        neighbour_list_frequency=int(neighbour_list_frequency),
        redistribute_charge=bool(redistribute_charge),
    )

    # Extract Sire's prepared OpenMM System (zeroed QM-QM bonded/nonbonded, PME NonbondedForce
    # with QM charges=0 and QM-MM LJ intact, rigid water constraints, flexible QM solute).
    nonbonded = (
        {"cutoff": f"{float(cut_A):g}A", "cutoff_type": "PME"} if phase == "water" else {"cutoff_type": "none"}
    )
    dyn = mols_qm.dynamics(
        timestep=f"{float(dt_ps) * 1000.0:g}fs",
        temperature=f"{temperature_k:g}K",
        **nonbonded,
        constraint="h_bonds",
        perturbable_constraint="none",
        platform="CPU",
        qm_engine=engine,
    )
    somm = dyn._d._omm_mols
    sys_omm = somm.getSystem()
    state0 = somm.getState(getPositions=True)
    pos0 = state0.getPositions(asNumpy=True)
    box0 = state0.getPeriodicBoxVectors()
    if phase == "gas" and sys_omm.getNumParticles() != n_solute:
        raise RuntimeError(f"Gas system has {sys_omm.getNumParticles()} particles, expected {n_solute} solute atoms")

    # Verify rigid-water / flexible-solute constraint partitioning.
    n_qm_constraints = 0
    for c_idx in range(sys_omm.getNumConstraints()):
        p1, p2, _ = sys_omm.getConstraintParameters(c_idx)
        if p1 < n_solute or p2 < n_solute:
            n_qm_constraints += 1
    if n_qm_constraints != 0:
        raise RuntimeError(
            f"Expected 0 constraints on solute atoms 0..{n_solute - 1}, found {n_qm_constraints}"
        )

    # Partition forces: QMForce in group 1, all MM + restraint forces in group 0.
    found_qm_force = False
    for f in sys_omm.getForces():
        if "QMForce" in f.getName():
            f.setForceGroup(QM_EMLE_FORCE_GROUP)
            found_qm_force = True
        else:
            f.setForceGroup(MM_AND_RESTRAINT_FORCE_GROUP)
    if not found_qm_force:
        raise RuntimeError("Sire OpenMM System does not contain a QMForce")

    # Add RC umbrella restraint and optional Proposal #65 flat-bottom upper wall.
    rc_force = build_rc_umbrella_force(
        rc_info["iat"],
        rc_info["rstwt"],
        rc0_A=rc0_A,
        k_amber=rc_info["k_amber"],
        force_group=MM_AND_RESTRAINT_FORCE_GROUP,
    )
    sys_omm.addForce(rc_force)

    if sum_wall_enabled:
        if sum_wall_r3_A is None or sum_wall_r4_A is None:
            raise ValueError("sum_wall_r3_A and sum_wall_r4_A are required when sum_wall_enabled=True")
        wall_force = build_sum_wall_force(
            rc_info["reactive_bond_iat"],
            r3_A=sum_wall_r3_A,
            r4_A=sum_wall_r4_A,
            k_amber=sum_wall_k_amber,
            force_group=MM_AND_RESTRAINT_FORCE_GROUP,
        )
        sys_omm.addForce(wall_force)

    if phi_restraint is not None:
        sys_omm.addForce(build_phi_restraint_force(*phi_restraint, force_group=MM_AND_RESTRAINT_FORCE_GROUP))

    integrator = openmm.LangevinMiddleIntegrator(
        temperature_k * unit.kelvin,
        float(gamma_ln_ps_inv) / unit.picosecond,
        float(dt_ps) * unit.picosecond,
    )
    integrator.setRandomNumberSeed(int(seed))

    if phase == "gas":
        # sire's QMForce minimum-images the QM atoms in the context box even without PBC (the default
        # box is the solute's bounding box, which splits the molecule); 100 nm makes that a no-op.
        sys_omm.setDefaultPeriodicBoxVectors(
            openmm.Vec3(100.0, 0.0, 0.0), openmm.Vec3(0.0, 100.0, 0.0), openmm.Vec3(0.0, 0.0, 100.0)
        )

    platform_obj = openmm.Platform.getPlatformByName(str(openmm_platform))
    ctx = openmm.Context(sys_omm, integrator, platform_obj)
    if phase == "water":
        ctx.setPeriodicBoxVectors(*box0)
    ctx.setPositions(pos0)

    # Restore velocities from .rst7 if requested and present; otherwise draw Maxwell-Boltzmann.
    rst_data = read_amber_rst7(init_rst7_path)
    used_seed_vel = False
    if use_seed_velocities and rst_data["velocities_A_ps"] is not None:
        vel_nm_ps = rst_data["velocities_A_ps"] * 0.1
        ctx.setVelocities(vel_nm_ps * (unit.nanometer / unit.picosecond))
        ctx.applyVelocityConstraints(1e-6)
        used_seed_vel = True
    else:
        ctx.setVelocitiesToTemperature(temperature_k * unit.kelvin, int(seed))

    return {
        "context": ctx,
        "integrator": integrator,
        "system": sys_omm,
        "engine": engine,
        "sire_dynamics": dyn,  # Keep alive so underlying C++ QMForce callback handle stays valid.
        "used_seed_velocities": used_seed_vel,
        "initial_time_ps": float(rst_data["time_ps"]),
        "n_constraints": int(sys_omm.getNumConstraints()),
    }


def _save_context_rst7(ctx, path: Path, time_ps: float, title: str = "AVE", phase: str = "water") -> np.ndarray:
    """Save current OpenMM Context coordinates, velocities, and box (water only) to NetCDF ``.rst7``."""
    from openmm import unit

    state = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=(phase == "water"))
    coords_A = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    vel_A_ps = state.getVelocities(asNumpy=True).value_in_unit(unit.angstrom / unit.picosecond)
    lengths_angles = None
    if phase == "water":
        box_nm = [v.value_in_unit(unit.nanometer) for v in state.getPeriodicBoxVectors()]
        lengths_angles = box_vectors_nm_to_lengths_angles(box_nm)
    write_amber_netcdf_rst7(
        path,
        coords_A=coords_A,
        velocities_A_ps=vel_A_ps,
        box_lengths_angles=lengths_angles,
        time_ps=time_ps,
        title=title,
    )
    return coords_A


def _find_next_part(wdir: Path) -> int:
    part = 1
    while True:
        tag = f"{part:02d}"
        done_p = wdir / f"part{tag}_done.json"
        rst_p = wdir / f"prod_part{tag}.rst7"
        if not (done_p.is_file() and rst_p.is_file() and rst_p.stat().st_size > 0):
            break
        try:
            d = json.loads(done_p.read_text(encoding="utf-8"))
            exp = d.get("expected_nsteps")
            fin = d.get("final_nstep")
            if d.get("status") != "completed" or not isinstance(exp, int) or exp <= 0 or fin != exp:
                break
        except Exception:
            break
        part += 1
    return part


def _check_later_completed_parts(wdir: Path, target_part: int) -> None:
    later = []
    for p in sorted(wdir.glob("part*_done.json")):
        m = _PART_DONE_RE.fullmatch(p.name)
        if m and int(m.group(1)) > target_part:
            later.append(p.name)
    if later:
        raise ValueError(
            f"{wdir.name}: refusing to rerun part {target_part:02d} while later completed marker(s) "
            f"exist ({', '.join(later)}); remove later parts explicitly first."
        )


def _is_marker_completed(done_path: Path, rst_path: Path) -> bool:
    if not (done_path.is_file() and rst_path.is_file() and rst_path.stat().st_size > 0):
        return False
    try:
        data = json.loads(done_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("status") != "completed":
            return False
        read_amber_rst7(rst_path)
        return True
    except Exception:
        return False


def _collect_software_versions() -> dict:
    pkgs = {}
    for pkg in ("sire", "openmm", "emle-engine", "mace-torch", "torch", "ase", "numpy", "scipy"):
        try:
            pkgs[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkgs[pkg] = None
    return {"python": platform.python_version(), "packages": pkgs}


def run_md_segment(
    *,
    ctx,
    integrator,
    calc,
    nsteps: int,
    start_step: int,
    part: int,
    dt_ps: float,
    dumpave_stride: int,
    capture_stride: int,
    capture_enabled: bool,
    part_snap_dir: Optional[Path],
    iat_1based: Sequence[int],
    rstwt: Sequence[float],
    reactive_bond_iat_1based: Sequence[int],
    n_solute: int,
    phase: str = "water",
    sum_wall_enabled: bool = True,
    log_phi: bool = False,
) -> dict:
    """Run ``nsteps`` of OpenMM MD, collecting DUMPAVE rows and exact lossless snapshots."""
    from openmm import unit

    nsteps = int(nsteps)
    dumpave_stride = max(1, int(dumpave_stride))
    capture_stride = max(1, int(capture_stride))

    # Build sorted event steps in [0, nsteps].
    event_steps = set(range(0, nsteps + 1, dumpave_stride))
    event_steps.add(nsteps)
    capture_local_steps = set()
    if capture_enabled:
        for ls in range(0, nsteps):
            if (start_step + ls) % capture_stride == 0:
                capture_local_steps.add(ls)
                event_steps.add(ls)
    sorted_events = sorted(event_steps)

    dumpave_rows = []
    phi_rows = []
    n_captured = 0
    cur_step = 0

    for target_step in sorted_events:
        delta = target_step - cur_step
        if delta > 0:
            integrator.step(delta)
            cur_step = target_step

        pos_state = ctx.getState(getPositions=True, enforcePeriodicBox=(phase == "water"))
        pos_A = pos_state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        if not np.all(np.isfinite(pos_A[:n_solute])):
            raise RuntimeError(f"Non-finite solute coordinates at part={part}, local_step={cur_step}")

        rc_a, s_a, _, _ = compute_rc_and_sum(
            pos_A[:n_solute], iat_1based, rstwt, reactive_bond_iat_1based
        )
        if (cur_step % dumpave_stride == 0) or (cur_step in capture_local_steps):
            dumpave_rows.append((cur_step, rc_a, s_a))
            if log_phi:
                phi_rows.append((cur_step, compute_phi_deg(pos_A[:n_solute])))

        if cur_step in capture_local_steps and part_snap_dir is not None:
            calc.arm_capture()
            ctx.getState(getEnergy=True, groups={QM_EMLE_FORCE_GROUP})
            cap = calc.pop_capture()
            if cap is None:
                raise RuntimeError(
                    f"QMForce callback did not capture state at part={part}, local_step={cur_step}"
                )
            write_snapshot_dir(
                part_snap_dir,
                local_step=cur_step,
                md_step=start_step + cur_step,
                part=part,
                dt_ps=dt_ps,
                atomic_numbers=cap["atomic_numbers"],
                xyz_qm_A=cap["xyz_qm_A"],
                charges_mm=cap["charges_mm"],
                xyz_mm_A=cap["xyz_mm_A"],
                e_tot_Eh=cap["e_tot_Eh"],
                grad_qm_Eh_bohr=cap["grad_qm_Eh_bohr"],
                grad_mm_Eh_bohr=cap["grad_mm_Eh_bohr"],
                e_vac_Eh=cap["e_vac_Eh"],
                e_emb_Eh=cap["e_emb_Eh"],
                phase=phase,
            )
            n_captured += 1

    return {
        "dumpave_rows": dumpave_rows,
        "phi_rows": phi_rows,
        "n_captured": n_captured,
        "final_nstep": cur_step,
    }


def prepare_run_metadata(
    *,
    outdir: Path,
    rc_path: Path,
    rc_info: dict,
    grid_centers: np.ndarray,
    grid_mode: str,
    window_indices: list[int],
    run_id: str,
    mace_model_label: str,
    mace_commit: str,
    mace_sha256: str,
    mace_weights_sha256: Optional[str],
    emle_model_label: str,
    emle_sha256: Optional[str],
    args,
    box_check: Optional[dict],
) -> tuple[Path, str, dict]:
    """Copy ``rc.json`` and write ``run_manifest.json`` atomically (compatible with ``d_extract.py``)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dst_rc = outdir / "rc.json"
    if rc_path.resolve() != dst_rc.resolve():
        _atomic_write_bytes(dst_rc, rc_path.read_bytes())
    rc_sha256 = sha256_file(dst_rc)

    sum_wall_enabled = not bool(args.no_sum_wall)
    sum_wall_r3 = (
        [
            round(d_prepare.compute_sum_wall_bounds(float(c), args.sum_wall_margin, args.sum_wall_width)[0], 6)
            for c in grid_centers
        ]
        if sum_wall_enabled
        else None
    )
    phase = args.phase
    manifest = {
        "schema": "stage_d_run_manifest_v1",
        "engine": "openmm_sire_emle",
        "run_id": run_id,
        "phase": phase,
        "phases": [phase],
        "grid_mode": grid_mode,
        "grid_mode_by_phase": {phase: grid_mode},
        "rc_json": "rc.json",
        "rc_json_sha256": rc_sha256,
        "temperature_K": rc_info["temperature_K"],
        "k_amber": rc_info["k_amber"],
        "k_harmonic": rc_info["k_harmonic"],
        "amber_disang": {"iat": rc_info["iat"], "rstwt": rc_info["rstwt"]},
        "sum_wall_enabled": sum_wall_enabled,
        "sum_wall_margin_A": float(args.sum_wall_margin) if sum_wall_enabled else None,
        "sum_wall_k_amber": float(args.sum_wall_k) if sum_wall_enabled else None,
        "sum_wall_width_A": float(args.sum_wall_width) if sum_wall_enabled else None,
        # #157: one outdir per phi centre (window dirs are keyed by rc window only).
        "phi_restraint": (
            {"atoms_1based": list(PHI_ATOMS_1BASED), "energy": "k*dphi^2 (no 1/2), dphi periodic", "phi0_deg": float(args.phi_restraint[0]),
             "k_kcal_per_deg2": float(args.phi_restraint[1])}
            if getattr(args, "phi_restraint", None) else None
        ),
        "sum_wall_r3_per_window": sum_wall_r3,
        "sum_wall_r3_by_phase": {phase: sum_wall_r3} if sum_wall_enabled else None,
        "n_windows_total": int(len(grid_centers)),
        "n_windows_by_phase": {phase: int(len(grid_centers))},
        "windows_prepared": list(window_indices),
        "windows_prepared_by_phase": {phase: list(window_indices)},
        "mace_model": mace_model_label,
        "mace_model_commit": mace_commit,
        "mace_model_sha256": mace_sha256,
        **({"mace_weights_sha256": mace_weights_sha256} if mace_weights_sha256 else {}),
        "mace_energy_origin_by_phase": {phase: ("elemental_offsets_excluded" if phase == "water" else "total_with_elemental_offsets")},
        **({"embedding_field_convention": f"sire_atomwise_{float(args.qmcut):g}A"} if phase == "water" else {}),
        "emle_model": emle_model_label,
        "emle_model_sha256": emle_sha256,
        "emle_alpha_mode": args.alpha_mode,
        "device": args.device,
        "emle_device": args.emle_device or args.device,
        "openmm_platform": args.openmm_platform,
        "dtype": args.dtype,
        "ensemble_md": "nvt",
        "md_settings": {
            "dt_ps": float(args.dt),
            "gamma_ln_ps_inv": float(args.gamma_ln),
            "cut_A": float(args.cut),
            "qmcut_A": float(args.qmcut),
            "neighbour_list_frequency": int(args.neighbour_list_frequency),
            "min_steps": int(args.min_steps),
            "eq_steps": int(args.eq_steps),
            "prod_steps": int(args.prod_steps),
            "dumpave_stride": int(args.dumpave_stride),
            "capture_stride": int(args.capture_stride),
            "seed": int(args.seed),
        },
        "box_qmcut_check": box_check,
        "software_versions": _collect_software_versions(),
    }

    manifest_path = outdir / "run_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Guard against silently mixing incompatible Hamiltonians/grids into an existing outdir.
        for key in (
            "engine",
            "phase",
            "rc_json_sha256",
            "grid_mode",
            "mace_model_sha256",
            "emle_model_sha256",
            "emle_alpha_mode",
            "sum_wall_enabled",
            "embedding_field_convention",
            "phi_restraint",
        ):
            if key in existing and existing.get(key) != manifest.get(key):
                raise ValueError(
                    f"Refusing to overwrite {manifest_path}: existing {key}={existing.get(key)!r} "
                    f"!= new {manifest.get(key)!r}. Use a fresh --outdir for a different run configuration."
                )
        # Merge windows_prepared cleanly if concurrent/sequential workers run disjoint subsets.
        prev_wins = set(existing.get("windows_prepared") or [])
        merged_wins = sorted(prev_wins | set(window_indices))
        manifest["windows_prepared"] = merged_wins
        manifest["windows_prepared_by_phase"] = {phase: merged_wins}
    _atomic_write_json(manifest_path, manifest)
    return dst_rc, rc_sha256, manifest


def run_window(
    *,
    wdir: Path,
    window_id: int,
    rc0_A: float,
    grid_mode: str,
    rc_info: dict,
    rc_sha256: str,
    prmtop_path: Path,
    init_rst7_path: Path,
    calc,
    backend_name: str,
    mace_model_ref: str,
    mace_sha256: str,
    emle_sha256: Optional[str],
    args,
) -> dict:
    """Run min -> eq -> restartable prod part(s) for one umbrella window of ``args.phase``."""
    phase = args.phase
    wdir = Path(wdir)
    wdir.mkdir(parents=True, exist_ok=True)
    win_tag = f"w{window_id:02d}"
    phi_restraint = tuple(float(x) for x in args.phi_restraint) if getattr(args, "phi_restraint", None) else None
    sum_wall_enabled = not bool(args.no_sum_wall)
    wall_r3, wall_r4 = (
        d_prepare.compute_sum_wall_bounds(rc0_A, args.sum_wall_margin, args.sum_wall_width)
        if sum_wall_enabled
        else (None, None)
    )

    # Write canonical disang.rst for provenance parity with d_extract.py.
    disang_txt = d_prepare.format_disang(
        rc_info["iat"],
        rc_info["rstwt"],
        rc0_A,
        rc_info["k_amber"],
        sum_wall_enabled=sum_wall_enabled,
        sum_wall_iat=rc_info["reactive_bond_iat"],
        sum_wall_r3=wall_r3,
        sum_wall_r4=wall_r4,
        sum_wall_k=args.sum_wall_k,
    )
    disang_path = wdir / "disang.rst"
    disang_bytes = disang_txt.encode("utf-8")
    if disang_path.is_file():
        existing_bytes = disang_path.read_bytes()
        if existing_bytes.replace(b"\r\n", b"\n") == disang_bytes:
            disang_bytes = existing_bytes
        else:
            existing_markers = list(wdir.glob("*_done.json"))
            if existing_markers:
                raise ValueError(
                    f"{win_tag}: refusing to modify disang.rst while completed marker(s) exist"
                )
            _atomic_write_bytes(disang_path, disang_bytes)
    else:
        _atomic_write_bytes(disang_path, disang_bytes)
    disang_sha256 = sha256_file(disang_path)
    prmtop_sha256 = sha256_file(prmtop_path)

    wmeta = {
        "run_id": args.run_id,
        "phase": phase,
        "engine": "openmm_sire_emle",
        "mace_energy_origin": ("elemental_offsets_excluded" if phase == "water" else "total_with_elemental_offsets"),
        **({"embedding_field_convention": f"sire_atomwise_{float(args.qmcut):g}A"} if phase == "water" else {}),
        "window_id": int(window_id),
        "window_tag": win_tag,
        "grid_mode": grid_mode,
        "rc0_A": float(rc0_A),
        "k_amber": float(rc_info["k_amber"]),
        "k_harmonic": float(rc_info["k_harmonic"]),
        "temperature_K": float(rc_info["temperature_K"]),
        "dt_ps": float(args.dt),
        "min_steps": int(args.min_steps),
        "eq_steps": int(args.eq_steps),
        "prod_steps": int(args.prod_steps),
        "dumpave_stride": int(args.dumpave_stride),
        "capture_stride": int(args.capture_stride),
        "ensemble_md": "nvt",
        "base_seed": int(args.seed),
        "mace_model": mace_model_ref,
        "device": args.device,
        "emle_device": args.emle_device or args.device,
        "openmm_platform": args.openmm_platform,
        "dtype": args.dtype,
        "prmtop": d_prepare._relative_or_given(prmtop_path, wdir),
        "init_rst7": d_prepare._relative_or_given(init_rst7_path, wdir),
        "sum_wall_enabled": sum_wall_enabled,
        "sum_wall_r3_A": round(wall_r3, 6) if sum_wall_enabled else None,
        "sum_wall_r4_A": round(wall_r4, 6) if sum_wall_enabled else None,
        "sum_wall_k_amber": float(args.sum_wall_k) if sum_wall_enabled else None,
        "phi_restraint": (
            {"atoms_1based": list(PHI_ATOMS_1BASED), "energy": "k*dphi^2 (no 1/2), dphi periodic", "phi0_deg": phi_restraint[0], "k_kcal_per_deg2": phi_restraint[1]}
            if phi_restraint is not None else None
        ),
    }
    _atomic_write_json(wdir / "window_meta.json", wmeta)

    common_prov = {
        "engine": "openmm_sire_emle",
        "rc_json_sha256": rc_sha256,
        "mace_model_sha256": mace_sha256,
        "mace_energy_origin": ("elemental_offsets_excluded" if phase == "water" else "total_with_elemental_offsets"),
        "emle_model_sha256": emle_sha256,
        "prmtop_sha256": prmtop_sha256,
        "disang_sha256": disang_sha256,
        "backend": backend_name,
        "method": "electrostatic",
    }

    eq_completed = _is_marker_completed(wdir / "eq_done.json", wdir / "eq.rst7")
    min_completed = _is_marker_completed(wdir / "min_done.json", wdir / "min.rst7")

    # Stage 1: Optional minimization.
    if (not args.skip_min) and args.min_steps > 0 and (not eq_completed) and (not min_completed):
        import openmm

        sim_min = build_openmm_water_context(
            prmtop_path=prmtop_path,
            init_rst7_path=init_rst7_path,
            calc=calc,
            rc_info=rc_info,
            rc0_A=rc0_A,
            sum_wall_enabled=sum_wall_enabled,
            sum_wall_r3_A=wall_r3,
            sum_wall_r4_A=wall_r4,
            sum_wall_k_amber=args.sum_wall_k,
            phi_restraint=phi_restraint,
            dt_ps=args.dt,
            gamma_ln_ps_inv=args.gamma_ln,
            cut_A=args.cut,
            qmcut_A=args.qmcut,
            neighbour_list_frequency=args.neighbour_list_frequency,
            openmm_platform=args.openmm_platform,
            seed=args.seed + window_id,
            use_seed_velocities=False,
            phase=phase,
        )
        t0 = time.perf_counter()
        openmm.LocalEnergyMinimizer.minimize(sim_min["context"], maxIterations=int(args.min_steps))
        wall_s = time.perf_counter() - t0
        _save_context_rst7(sim_min["context"], wdir / "min.rst7", time_ps=0.0, title=f"AVE {win_tag} min", phase=phase)
        _atomic_write_json(
            wdir / "min_done.json",
            {
                "status": "completed",
                "nsteps": int(args.min_steps),
                "wall_seconds": round(wall_s, 4),
                **common_prov,
            },
        )
        min_completed = True
        del sim_min

    # Stage 2: Equilibration.
    if (not args.skip_eq) and args.eq_steps > 0 and (not eq_completed):
        eq_inpcrd = (wdir / "min.rst7") if (min_completed and (wdir / "min.rst7").is_file()) else init_rst7_path
        eq_seed = int(args.seed) + int(window_id)
        sim_eq = build_openmm_water_context(
            prmtop_path=prmtop_path,
            init_rst7_path=eq_inpcrd,
            calc=calc,
            rc_info=rc_info,
            rc0_A=rc0_A,
            sum_wall_enabled=sum_wall_enabled,
            sum_wall_r3_A=wall_r3,
            sum_wall_r4_A=wall_r4,
            sum_wall_k_amber=args.sum_wall_k,
            phi_restraint=phi_restraint,
            dt_ps=args.dt,
            gamma_ln_ps_inv=args.gamma_ln,
            cut_A=args.cut,
            qmcut_A=args.qmcut,
            neighbour_list_frequency=args.neighbour_list_frequency,
            openmm_platform=args.openmm_platform,
            seed=eq_seed,
            use_seed_velocities=(not args.reset_velocities) and (eq_inpcrd == init_rst7_path),
            phase=phase,
        )
        t0 = time.perf_counter()
        eq_res = run_md_segment(
            ctx=sim_eq["context"],
            integrator=sim_eq["integrator"],
            calc=calc,
            nsteps=int(args.eq_steps),
            start_step=0,
            part=0,
            dt_ps=float(args.dt),
            dumpave_stride=int(args.dumpave_stride),
            capture_stride=int(args.capture_stride),
            capture_enabled=False,
            part_snap_dir=None,
            iat_1based=rc_info["iat"],
            rstwt=rc_info["rstwt"],
            reactive_bond_iat_1based=rc_info["reactive_bond_iat"],
            n_solute=int(rc_info["n_solute_atoms"]),
            phase=phase,
            sum_wall_enabled=sum_wall_enabled,
            log_phi=phi_restraint is not None,
        )
        wall_s = max(1e-9, time.perf_counter() - t0)
        write_dumpave_file(wdir / "rc_eq.dat", eq_res["dumpave_rows"], include_sum=sum_wall_enabled)
        if phi_restraint is not None:
            write_dumpave_file(wdir / "phi_eq.dat", eq_res["phi_rows"], include_sum=False)
        _save_context_rst7(
            sim_eq["context"],
            wdir / "eq.rst7",
            time_ps=float(args.eq_steps) * float(args.dt),
            title=f"AVE {win_tag} eq",
            phase=phase,
        )
        ms_per_step = 1000.0 * wall_s / max(1, int(args.eq_steps))
        _atomic_write_json(
            wdir / "eq_done.json",
            {
                "status": "completed",
                "nsteps": int(args.eq_steps),
                "final_nstep": int(eq_res["final_nstep"]),
                "dt_ps": float(args.dt),
                "ig": eq_seed,
                "wall_seconds": round(wall_s, 4),
                "ms_per_step": round(ms_per_step, 4),
                **common_prov,
            },
        )
        eq_completed = True
        del sim_eq

    # Stage 3: Production part(s).
    start_part = int(args.part) if args.part is not None else _find_next_part(wdir)
    part_summaries = []

    for offset in range(int(args.parts_to_run)):
        part = start_part + offset
        tag = f"{part:02d}"
        _check_later_completed_parts(wdir, part)
        part_seed = int(args.seed) + 10000 * part + int(window_id)

        if part == 1:
            start_step = 0
            if eq_completed and (wdir / "eq.rst7").is_file():
                inpcrd = wdir / "eq.rst7"
                use_vel = True
            elif (wdir / "min.rst7").is_file():
                inpcrd = wdir / "min.rst7"
                use_vel = False
            else:
                inpcrd = init_rst7_path
                use_vel = not bool(args.reset_velocities)
        else:
            prev_tag = f"{part - 1:02d}"
            prev_done_p = wdir / f"part{prev_tag}_done.json"
            prev_rst_p = wdir / f"prod_part{prev_tag}.rst7"
            if not _is_marker_completed(prev_done_p, prev_rst_p):
                raise RuntimeError(
                    f"{win_tag}: previous part {prev_tag} is not cleanly completed ({prev_done_p})"
                )
            prev_done = json.loads(prev_done_p.read_text(encoding="utf-8"))
            start_step = int(prev_done["end_step"])
            inpcrd = prev_rst_p
            use_vel = True

        # Clean any partial/interrupted artifacts for this part before running.
        part_snap_dir = wdir / "snapshots" / f"part{tag}"
        if part_snap_dir.exists():
            shutil.rmtree(part_snap_dir)
        for stale in (
            wdir / f"rc_prod_part{tag}.dat",
            wdir / f"phi_prod_part{tag}.dat",
            wdir / f"prod_part{tag}.rst7",
            wdir / f"part{tag}_done.json",
        ):
            if stale.exists():
                stale.unlink()

        sim_prod = build_openmm_water_context(
            prmtop_path=prmtop_path,
            init_rst7_path=inpcrd,
            calc=calc,
            rc_info=rc_info,
            rc0_A=rc0_A,
            sum_wall_enabled=sum_wall_enabled,
            sum_wall_r3_A=wall_r3,
            sum_wall_r4_A=wall_r4,
            sum_wall_k_amber=args.sum_wall_k,
            phi_restraint=phi_restraint,
            dt_ps=args.dt,
            gamma_ln_ps_inv=args.gamma_ln,
            cut_A=args.cut,
            qmcut_A=args.qmcut,
            neighbour_list_frequency=args.neighbour_list_frequency,
            openmm_platform=args.openmm_platform,
            seed=part_seed,
            use_seed_velocities=use_vel,
            phase=phase,
        )

        t0 = time.perf_counter()
        prod_res = run_md_segment(
            ctx=sim_prod["context"],
            integrator=sim_prod["integrator"],
            calc=calc,
            nsteps=int(args.prod_steps),
            start_step=start_step,
            part=part,
            dt_ps=float(args.dt),
            dumpave_stride=int(args.dumpave_stride),
            capture_stride=int(args.capture_stride),
            capture_enabled=(not bool(args.no_capture)),
            part_snap_dir=part_snap_dir,
            iat_1based=rc_info["iat"],
            rstwt=rc_info["rstwt"],
            reactive_bond_iat_1based=rc_info["reactive_bond_iat"],
            n_solute=int(rc_info["n_solute_atoms"]),
            phase=phase,
            sum_wall_enabled=sum_wall_enabled,
            log_phi=phi_restraint is not None,
        )
        wall_s = max(1e-9, time.perf_counter() - t0)

        end_step = start_step + int(prod_res["final_nstep"])
        write_dumpave_file(wdir / f"rc_prod_part{tag}.dat", prod_res["dumpave_rows"], include_sum=sum_wall_enabled)
        if phi_restraint is not None:
            write_dumpave_file(wdir / f"phi_prod_part{tag}.dat", prod_res["phi_rows"], include_sum=False)
        _save_context_rst7(
            sim_prod["context"],
            wdir / f"prod_part{tag}.rst7",
            time_ps=float(end_step) * float(args.dt),
            title=f"AVE {win_tag} part{tag}",
            phase=phase,
        )

        ms_per_step = 1000.0 * wall_s / max(1, int(prod_res["final_nstep"]))
        ps_per_day = (int(prod_res["final_nstep"]) * float(args.dt)) / (wall_s / 86400.0)
        done_rec = {
            "part": int(part),
            "part_tag": tag,
            "status": "completed",
            "start_step": int(start_step),
            "step_offset": int(start_step),
            "expected_nsteps": int(args.prod_steps),
            "nstlim": int(args.prod_steps),
            "final_nstep": int(prod_res["final_nstep"]),
            "end_step": int(end_step),
            "dt_ps": float(args.dt),
            "start_time_ps": round(start_step * float(args.dt), 9),
            "end_time_ps": round(end_step * float(args.dt), 9),
            "ig": int(part_seed),
            "irest": 1 if sim_prod["used_seed_velocities"] else 0,
            "n_snapshots_captured": int(prod_res["n_captured"]),
            "wall_seconds": round(wall_s, 4),
            "ms_per_step": round(ms_per_step, 4),
            "ps_per_day": round(ps_per_day, 2),
            **common_prov,
        }
        _atomic_write_json(wdir / f"part{tag}_done.json", done_rec)
        part_summaries.append(done_rec)
        print(
            f"[{win_tag} RC0={rc0_A:+.2f} A] part{tag}: {prod_res['final_nstep']} steps in {wall_s:.2f}s "
            f"({ms_per_step:.2f} ms/step, {ps_per_day:.1f} ps/day, {prod_res['n_captured']} snapshots)",
            flush=True,
        )
        del sim_prod

    return {"window_id": int(window_id), "window_tag": win_tag, "parts": part_summaries}


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Stage D OpenMM + Sire/EMLE water ML/MM umbrella-sampling runner."
    )
    p.add_argument("--rc-json", default=str(d_prepare.DEFAULT_RC_JSON), help="Path to Stage A system/rc.json")
    p.add_argument("--outdir", required=True, help="Output Stage D run directory")
    p.add_argument("--run-id", required=True, help="Stage D run identifier (e.g. 'd1_water_omm')")
    p.add_argument(
        "--phase",
        choices=("water", "gas"),
        default="water",
        help="water: EMLE-embedded solute in OPC3/PME; gas: solute alone in vacuum (no box, NoCutoff)",
    )
    p.add_argument(
        "--windows",
        default="base",
        help="0-based window subset: 'all' (water 0..68, gas 0..65), 'base' (0..45), 'extension' (water 46..68, gas 46..65), or explicit IDs/ranges (e.g. '21', '0-11', '0,21,46')",
    )
    p.add_argument(
        "--mace-model",
        default="models/stage-c-gas-v2/weights.json",
        help="Stage C weights.json (verified via c_mace_weights.py) or .model/.pt MACE file",
    )
    p.add_argument("--mace-commit", default="unknown", help="Git commit SHA of the MACE model")
    p.add_argument(
        "--external-backend",
        default=None,
        help="Optional Python callback 'module.function' overriding --mace-model (for testing/custom backends)",
    )
    p.add_argument("--emle-model", default=None, help="Optional custom EMLE .mat parameter file")
    p.add_argument(
        "--alpha-mode",
        choices=("species", "reference"),
        default="species",
        help="EMLE polarizability mode (default: species; use reference for models fitted in reference mode)",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="PyTorch device for MACE (and EMLE default)")
    p.add_argument("--emle-device", choices=("cpu", "cuda"), default=None, help="Optional separate PyTorch device for EMLE")
    p.add_argument(
        "--openmm-platform",
        choices=("CUDA", "CPU", "OpenCL", "Reference"),
        default=None,
        help="OpenMM platform (default: CUDA if --device cuda else CPU)",
    )
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32", help="MACE inference dtype")
    p.add_argument(
        "--ensemble-md",
        choices=("nvt", "npt"),
        default="nvt",
        help="Water MD ensemble: NVT only (npt is rejected)",
    )
    p.add_argument("--prmtop", default=None, help="Amber .prmtop (default: system/water.prmtop or system/gas.prmtop by --phase)")
    p.add_argument("--water-rst7", default=str(d_prepare.DEFAULT_WATER_RST7), help="Fallback water .rst7 if --init-dir omitted")
    p.add_argument("--gas-rst7", default=str(d_prepare.DEFAULT_GAS_RST7), help="Fallback gas .rst7 if --init-dir omitted")
    p.add_argument("--init-dir", default=None, help="Per-window Stage B1 seed directory (e.g. data/b1/water_seeds)")
    p.add_argument("--min-steps", type=int, default=0, help="Optional minimization iterations before eq (default 0 when B1-seeded)")
    p.add_argument("--eq-steps", type=int, default=500, help="Equilibration MD steps per window (default 500 = 0.5 ps)")
    p.add_argument("--prod-steps", type=int, default=5000, help="Production MD steps per part (default 5000 = 5.0 ps)")
    p.add_argument("--part", type=int, default=None, help="Explicit 1-based production part to run (default: auto next)")
    p.add_argument("--parts-to-run", type=int, default=1, help="Number of sequential production parts per window")
    p.add_argument("--skip-min", action="store_true", help="Skip minimization")
    p.add_argument("--skip-eq", action="store_true", help="Skip equilibration")
    p.add_argument("--reset-velocities", action="store_true", help="Redraw Maxwell-Boltzmann velocities instead of reading seed .rst7 velocities")
    p.add_argument("--dt", type=float, default=0.001, help="MD timestep in ps (default 0.001 = 1 fs)")
    p.add_argument("--gamma-ln", type=float, default=2.0, help="Langevin friction in ps^-1 (default 2.0)")
    p.add_argument("--cut", type=float, default=10.0, help="OpenMM PME nonbonded cutoff in A (default 10.0)")
    p.add_argument("--qmcut", type=float, default=12.0, help="Sire QM/MM point-charge cutoff in A (default 12.0)")
    p.add_argument(
        "--neighbour-list-frequency",
        type=int,
        default=0,
        help="Sire QM/MM neighbour list rebuild frequency (0 = exact per-step Wigner-Seitz cutoff, matching sander)",
    )
    p.add_argument("--dumpave-stride", type=int, default=10, help="RC/s log stride in steps (default 10)")
    p.add_argument("--capture-stride", type=int, default=50, help="Lossless snapshot capture stride in steps (default 50)")
    p.add_argument("--no-capture", action="store_true", help="Disable lossless snapshot capture")
    p.add_argument("--seed", type=int, default=2026, help="Base RNG seed (eq: seed+w, part p: seed+10000*p+w)")
    p.add_argument("--allow-small-box", action="store_true", help="Warn instead of failing periodic-box vs qmcut check")
    p.add_argument("--sum-wall-margin", type=float, default=d_prepare.DEFAULT_SUM_WALL_MARGIN_A)
    p.add_argument("--sum-wall-k", type=float, default=d_prepare.DEFAULT_SUM_WALL_K_AMBER)
    p.add_argument("--sum-wall-width", type=float, default=d_prepare.DEFAULT_SUM_WALL_WIDTH_A)
    p.add_argument("--no-sum-wall", action="store_true", help="Disable Proposal #65 flat-bottom upper wall")
    p.add_argument("--phi-restraint", type=float, nargs=2, default=None, metavar=("CENTER_DEG", "K_KCAL_PER_DEG2"),
                   help="#157: harmonic restraint on the C1-C2-O3-C4 torsion (periodic); logs phi_*.dat. "
                        "Not a 1D umbrella run: analyse with MBAR, not pmf.py")
    p.add_argument("--prepare-only", action="store_true", help="Validate inputs and write rc.json + run_manifest.json without running MD")
    return p.parse_args(argv)


def run_cli(args) -> list[dict]:
    if args.ensemble_md != "nvt":
        raise ValueError(
            f"Unsupported --ensemble-md {args.ensemble_md!r}: Stage D water ML/MM umbrella sampling is NVT-only."
        )
    if args.openmm_platform is None:
        args.openmm_platform = "CUDA" if args.device == "cuda" else "CPU"
    if args.dt <= 0 or not math.isfinite(args.dt):
        raise ValueError(f"--dt must be finite and > 0, got {args.dt!r}")
    if args.gamma_ln <= 0 or not math.isfinite(args.gamma_ln):
        raise ValueError(f"--gamma-ln must be finite and > 0, got {args.gamma_ln!r}")
    if args.prod_steps <= 0:
        raise ValueError(f"--prod-steps must be > 0, got {args.prod_steps!r}")
    if args.parts_to_run <= 0:
        raise ValueError(f"--parts-to-run must be > 0, got {args.parts_to_run!r}")
    if args.neighbour_list_frequency < 0:
        raise ValueError(f"--neighbour-list-frequency must be >= 0, got {args.neighbour_list_frequency!r}")
    if args.dumpave_stride < 1 or args.capture_stride < 1:
        raise ValueError("--dumpave-stride and --capture-stride must be >= 1")

    phase = args.phase
    rc_path = Path(args.rc_json)
    plan = load_rc_grid(rc_path, phase=phase, windows_spec=args.windows)
    rc_info = plan["rc_info"]
    window_indices = plan["window_indices"]
    grid_centers = plan["grid_centers"]
    grid_mode = plan["grid_mode"]

    if args.prmtop is None:
        args.prmtop = str(d_prepare.DEFAULT_WATER_PRMTOP if phase == "water" else d_prepare.DEFAULT_GAS_PRMTOP)
    prmtop_path = Path(args.prmtop)
    if not prmtop_path.is_file():
        raise FileNotFoundError(f"{phase.capitalize()} prmtop not found: {prmtop_path}")

    # Resolve per-window initial .rst7 seeds (fail-fast if --init-dir misses any window).
    init_rst7_map = {}
    if args.init_dir is not None:
        init_dir = Path(args.init_dir)
        if not init_dir.is_dir():
            raise FileNotFoundError(f"--init-dir not found: {init_dir}")
        missing = []
        for w in window_indices:
            found = d_prepare.resolve_init_rst7(init_dir, phase, f"w{w:02d}")
            if found is None:
                missing.append(f"w{w:02d}")
            else:
                init_rst7_map[w] = found
        if missing:
            raise FileNotFoundError(
                f"--init-dir {init_dir} missing seed .rst7 for window(s): {', '.join(missing)}"
            )
    else:
        fallback = Path(args.water_rst7 if phase == "water" else args.gas_rst7)
        if not fallback.is_file():
            raise FileNotFoundError(f"Fallback --{phase}-rst7 not found: {fallback}")
        for w in window_indices:
            init_rst7_map[w] = fallback

    # Periodic-box vs qmcut pre-flight check (same strict check as d_prepare.py).
    worst_chk = None
    failures = []
    for w in (window_indices if phase == "water" else []):
        chk = d_prepare.check_water_box_qmcut(rc_info, init_rst7_map[w], args.qmcut)
        if chk["checked"]:
            if worst_chk is None or chk["min_box_height_A"] < worst_chk["min_box_height_A"]:
                worst_chk = dict(chk)
                worst_chk["worst_window"] = f"w{w:02d}"
            if not chk["passed"]:
                failures.append((f"w{w:02d}", chk))
    if worst_chk is not None:
        worst_chk["windows_checked"] = len(window_indices)
        worst_chk["failed_windows"] = [lbl for lbl, _ in failures]
    if failures:
        worst_lbl, chk = min(failures, key=lambda item: item[1]["min_box_height_A"])
        msg = (
            f"Periodic water box ({worst_lbl}) min height {chk['min_box_height_A']:.3f} A "
            f"fails QM periodic check for qmcut={args.qmcut:.2f} A "
            f"(required > {chk['required_height_A']:.3f} A)."
        )
        if not args.allow_small_box:
            raise ValueError(msg)
        sys.stderr.write(f"WARNING: {msg}\n")

    # Load vacuum backend + EMLE calculator ONCE and reuse across all requested windows.
    mace_weights_sha = None
    if args.external_backend:
        ext_fn = load_external_vacuum_callback(args.external_backend)
        mace_label = f"external:{args.external_backend}"
        mace_sha = hashlib.sha256(mace_label.encode("utf-8")).hexdigest()
        backend_name = f"openmm_sire_external:{args.external_backend}"
        calc = (
            None
            if args.prepare_only
            else make_sire_emle_calculator(
                external_vacuum_fn=ext_fn,
                device=args.device,
                emle_device=args.emle_device,
                emle_model=args.emle_model,
                alpha_mode=args.alpha_mode,
                use_interaction_energy=True,
                mace_dtype=args.dtype,
            )
        )
    else:
        mace_path = Path(args.mace_model)
        mace_label = d_prepare._portable_label(str(mace_path))
        backend_name = "openmm_sire_mace_direct"
        if args.prepare_only:
            if not mace_path.is_file():
                raise FileNotFoundError(f"MACE model not found: {mace_path}")
            mace_sha = sha256_file(mace_path)
            if mace_path.suffix.lower() == ".json":
                import c_mace_weights

                mace_weights_sha = c_mace_weights.verify_descriptor(mace_path)["weights"]["sha256"]
            calc = None
        else:
            mace_mod, mace_info = load_mace_module(mace_path, device=args.device)
            mace_sha = mace_info["mace_model_sha256"]
            mace_weights_sha = mace_info["mace_weights_sha256"]
            calc = make_sire_emle_calculator(
                mace_module=mace_mod,
                device=args.device,
                emle_device=args.emle_device,
                emle_model=args.emle_model,
                alpha_mode=args.alpha_mode,
                # Gas keeps E0 offsets, as sander's d_orca_capture.mace_vacuum_backend does.
                use_interaction_energy=(phase == "water"),
                mace_dtype=args.dtype,
            )

    emle_label, emle_sha = _resolve_emle_param_path(
        args.emle_model, emle_module=(None if calc is None else calc._emle)
    )

    outdir = Path(args.outdir)
    _, rc_sha256, _ = prepare_run_metadata(
        outdir=outdir,
        rc_path=rc_path,
        rc_info=rc_info,
        grid_centers=grid_centers,
        grid_mode=grid_mode,
        window_indices=window_indices,
        run_id=args.run_id,
        mace_model_label=mace_label,
        mace_commit=args.mace_commit,
        mace_sha256=mace_sha,
        mace_weights_sha256=mace_weights_sha,
        emle_model_label=emle_label,
        emle_sha256=emle_sha,
        args=args,
        box_check=worst_chk,
    )

    if args.prepare_only:
        return []

    results = []
    for w in window_indices:
        wdir = outdir / phase / f"w{w:02d}"
        res = run_window(
            wdir=wdir,
            window_id=w,
            rc0_A=float(grid_centers[w]),
            grid_mode=grid_mode,
            rc_info=rc_info,
            rc_sha256=rc_sha256,
            prmtop_path=prmtop_path,
            init_rst7_path=init_rst7_map[w],
            calc=calc,
            backend_name=backend_name,
            mace_model_ref=mace_label,
            mace_sha256=mace_sha,
            emle_sha256=emle_sha,
            args=args,
        )
        results.append(res)
    return results


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        run_cli(args)
    except (ValueError, FileNotFoundError, make_stage_e_input.InputError, RuntimeError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
