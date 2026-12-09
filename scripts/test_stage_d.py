#!/usr/bin/env python3
"""Offline unit and integration tests for Stage D (d_prepare, d_orca_capture, d_extract).

Pure numpy + scipy + stdlib — requires no GPU, sander, emle-server, or MACE.
"""

import csv
import getpass
import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import b2_io  # noqa: E402
import b2_make_inputs  # noqa: E402
import d_extract  # noqa: E402
import d_orca_capture  # noqa: E402
import d_prepare  # noqa: E402
import make_stage_e_input  # noqa: E402
import pmf  # noqa: E402


REAL_RC_JSON = REPO_ROOT / "system" / "rc.json"
REAL_REACTANT_XYZ = REPO_ROOT / "system" / "reactant.xyz"


def _load_reactant_geom():
    lines = REAL_REACTANT_XYZ.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    syms, coords = [], []
    for line in lines[2 : 2 + n]:
        toks = line.split()
        syms.append(toks[0])
        coords.append([float(toks[1]), float(toks[2]), float(toks[3])])
    return syms, np.asarray(coords, dtype=float)


def _rotvec_matrix(v):
    v = np.asarray(v, dtype=float)
    th = float(np.linalg.norm(v))
    if th < 1e-15:
        return np.eye(3)
    k = v / th
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * kx + (1.0 - math.cos(th)) * (kx @ kx)


_GEOM_CACHE = {}

# Allyl fragment C4-C5-C6 with its hydrogens (0-based); moved rigidly so every non-reactive bond stays intact
_ALLYL_FRAGMENT = (3, 4, 5, 9, 10, 11, 12, 13)


def _geom_with_bonds(base_pos: np.ndarray, d_break: float, d_form: float) -> np.ndarray:
    """Return a geometry with d(O3-C4) = d_break and d(C1-C6) = d_form (indices 2/3 and 0/5).

    For the 14-atom solute the C4-C5-C6 allyl fragment (with its H atoms) is moved as a rigid
    body, so all non-reactive bonds keep their reference lengths and only the two reactive
    distances change. Other inputs fall back to moving C4 and C6 alone.
    """
    from scipy.optimize import least_squares

    pos = np.asarray(base_pos, dtype=float).copy()
    if len(pos) != 14:
        v_break = pos[3] - pos[2]
        v_form = pos[5] - pos[0]
        pos[3] = pos[2] + float(d_break) * v_break / np.linalg.norm(v_break)
        pos[5] = pos[0] + float(d_form) * v_form / np.linalg.norm(v_form)
        return pos
    frag = list(_ALLYL_FRAGMENT)
    centre = pos[frag].mean(axis=0)
    rel = pos[frag] - centre
    i_c4, i_c6 = frag.index(3), frag.index(5)

    def place(x):
        return centre + x[3:] + rel @ _rotvec_matrix(x[:3]).T

    def resid(x):
        q = place(x)
        return [
            np.linalg.norm(q[i_c4] - pos[2]) - float(d_break),
            np.linalg.norm(q[i_c6] - pos[0]) - float(d_form),
        ]

    x0 = np.zeros(6)
    # Start from a pure translation along O3->C4 so large separations converge quickly
    u = (pos[3] - pos[2]) / np.linalg.norm(pos[3] - pos[2])
    x0[3:] = (float(d_break) - np.linalg.norm(pos[3] - pos[2])) * u

    # Keep the fragment's atoms (H atoms especially) clear of the fixed vinyl-ether part,
    # except for the two reactive pairs whose distances are being set
    fixed = [i for i in range(14) if i not in frag]
    is_h = np.array([i >= 6 for i in range(14)])
    pa, pb, soft, hard = [], [], [], []
    for a, ia in enumerate(frag):
        for ib in fixed:
            if (ia, ib) in ((3, 2), (5, 0)):
                continue
            both_h, any_h = is_h[ia] and is_h[ib], is_h[ia] or is_h[ib]
            pa.append(a)
            pb.append(ib)
            soft.append(1.8 if both_h else (2.2 if any_h else 2.5))
            hard.append(1.2 if both_h else (1.7 if any_h else 2.0))
    pa, pb, soft, hard = np.array(pa), np.array(pb), np.array(soft), np.array(hard)

    def _dists(x):
        return np.linalg.norm(place(x)[pa] - pos[pb], axis=1)

    def clash(x):
        return float(np.sum(np.clip(soft - _dists(x), 0.0, None) ** 2))

    def hard_ok(x):
        return bool(np.all(_dists(x) >= hard))

    from scipy.optimize import minimize

    key0 = (float(d_break), float(d_form))
    cache = _GEOM_CACHE.setdefault(pos.tobytes(), {})
    if cache:
        near = min(cache, key=lambda k: (k[0] - key0[0]) ** 2 + (k[1] - key0[1]) ** 2)
        if (near[0] - key0[0]) ** 2 + (near[1] - key0[1]) ** 2 < 0.25 ** 2:
            sol = least_squares(resid, cache[near], method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
            if max(abs(r) for r in resid(sol.x)) <= 1e-9 and hard_ok(sol.x):
                cache[key0] = sol.x
                out = pos.copy()
                out[frag] = place(sol.x)
                return out

    best = None
    for k in range(12):
        start = x0.copy()
        if k:
            rng = np.random.default_rng(k)
            start[:3] = rng.normal(scale=1.0, size=3)
        sol0 = least_squares(resid, start, method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=5000)
        cons = [{"type": "eq", "fun": lambda x: np.asarray(resid(x))}]
        sol1 = minimize(clash, sol0.x, method="SLSQP", constraints=cons,
                        options={"ftol": 1e-12, "maxiter": 500})
        xs = sol1.x if np.all(np.isfinite(sol1.x)) else sol0.x
        sol = least_squares(resid, xs, method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
        if max(abs(r) for r in resid(sol.x)) > 1e-9:
            continue
        c = clash(sol.x)
        if best is None or c < best[0]:
            best = (c, sol.x)
        if c < 1e-12:
            break
    if best is None:
        raise ValueError(f"cannot place allyl fragment at d_break={d_break}, d_form={d_form}")
    if hard_ok(best[1]):
        cache[key0] = best[1]
    out = pos.copy()
    out[frag] = place(best[1])
    return out


def _bonds_for_rc(target_rc: float):
    """Return intact ``(d_break, d_form)`` matching ``_geom_with_rc``."""
    if target_rc <= -1.0:
        d_break = 1.43
        d_form = d_break - target_rc
    elif target_rc >= 1.0:
        d_form = 1.53
        d_break = d_form + target_rc
    else:
        d_break = 2.0 + 0.5 * target_rc
        d_form = 2.0 - 0.5 * target_rc
    return d_break, d_form


def _geom_with_rc(base_pos: np.ndarray, target_rc: float) -> np.ndarray:
    """Build an intact geometry with d(O3-C4) - d(C1-C6) == target_rc and min(d_break, d_form) <= 2.0 A."""
    d_break, d_form = _bonds_for_rc(target_rc)
    return _geom_with_bonds(base_pos, d_break, d_form)


def _write_ascii_rst7(path: Path, coords: np.ndarray, title: str = "rst7"):
    arr = np.asarray(coords, dtype=float).reshape(-1, 3)
    flat = arr.reshape(-1)
    lines = [title, f"{len(arr):5d}"]
    for i in range(0, len(flat), 6):
        lines.append("".join(f"{val:12.7f}" for val in flat[i : i + 6]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_nc_rst7(path: Path, coords: np.ndarray, version: int = 2):
    arr = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    with netcdf_file(str(path), "w", version=version) as nc:
        nc.Conventions = "AMBERRESTART"
        nc.ConventionVersion = "1.0"
        nc.createDimension("atom", arr.shape[0])
        nc.createDimension("spatial", 3)
        v = nc.createVariable("coordinates", "d", ("atom", "spatial"))
        v[:] = arr


def _write_nc_traj(path: Path, frames_coords, version: int = 2):
    arr = np.asarray(frames_coords, dtype=np.float32)
    with netcdf_file(str(path), "w", version=version) as nc:
        nc.Conventions = "AMBER"
        nc.ConventionVersion = "1.0"
        nc.createDimension("frame", arr.shape[0])
        nc.createDimension("atom", arr.shape[1])
        nc.createDimension("spatial", 3)
        v = nc.createVariable("coordinates", "f", ("frame", "atom", "spatial"))
        if arr.shape[0] > 0:
            v[:] = arr


def _write_snapshot(step_dir: Path, symbols, pos, part: int, md_step: int, dt_ps: float,
                    phase: str, energy_eh: float = -0.123456789012, local_step=None, status: str = "ok"):
    step_dir.mkdir(parents=True, exist_ok=True)
    xyz_lines = [f"{len(symbols):5d}", ""] + [
        f"{s:<2s} {x:20.16f} {y:20.16f} {z:20.16f}" for s, (x, y, z) in zip(symbols, pos)
    ]
    (step_dir / "inpfile.xyz").write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")

    inp_lines = ["! EnGrad", "! Angs NoUseSym"]
    n_mm = 0
    if phase == "water":
        inp_lines.append('%pointcharges "ptchrg.xyz"')
        # Two neutral OPC3 water molecules (6 point charges)
        pc_rows = [
            (-0.89517, 4.0 + 0.001 * md_step, 1.0, 0.5),
            (0.447585, 4.95, 1.0, 0.5),
            (0.447585, 3.70, 1.90, 0.5),
            (-0.89517, -4.5, -1.2, 2.0),
            (0.447585, -3.55, -1.2, 2.0),
            (0.447585, -4.80, -0.30, 2.0),
        ]
        n_mm = len(pc_rows)
        pc_lines = [f"{n_mm:6d}", ""] + [
            f"{q:20.16f} {x:20.16f} {y:20.16f} {z:20.16f}" for q, x, y, z in pc_rows
        ]
        (step_dir / "ptchrg.xyz").write_text("\n".join(pc_lines) + "\n", encoding="utf-8")
    inp_lines.append("*xyzfile 0 1 inpfile.xyz")
    (step_dir / "orc_job.inp").write_text("\n".join(inp_lines) + "\n", encoding="utf-8")

    engrad_lines = [
        "# The current total energy in Eh",
        "#",
        f"{energy_eh:22.12f}",
        "# The current gradient in Eh/bohr",
        "#",
    ] + [f"{0.0:16.10f}" for _ in range(3 * len(symbols))]
    (step_dir / "orc_job.engrad").write_text("\n".join(engrad_lines) + "\n", encoding="utf-8")

    lstep = md_step if local_step is None else int(local_step)
    meta = {
        "status": status,
        "call_index": lstep,
        "local_step": lstep,
        "md_step": md_step,
        "time_ps": round(md_step * dt_ps, 9),
        "part": part,
        "n_mm_sites": n_mm,
        "server_energy_Eh": energy_eh,
        "files": ["orc_job.inp", "inpfile.xyz", "orc_job.engrad"] + (["ptchrg.xyz"] if phase == "water" else []),
    }
    (step_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


class TestStageDPrepare(unittest.TestCase):
    def test_portable_gas_weights_and_copied_backend(self):
        descriptor = REPO_ROOT / "models/stage-c-gas-v1/weights.json"
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td) / "run"
            args = d_prepare.parse_args([
                "--run-id", "weights_check", "--rc-json", str(REAL_RC_JSON), "--outdir", str(outdir),
                "--mace-model", str(descriptor), "--phase", "gas", "--device", "cpu", "--windows", "4",
            ])
            args.phase = "both"
            manifest = d_prepare.prepare(args)
            water = outdir / "water/w04"
            config = (water / "emle_config.yaml").read_text()
            self.assertIn("external_backend: d_orca_capture.mace_water_vacuum_backend", config)
            self.assertIn("method: electrostatic", config)
            self.assertNotIn("mace_model:", config)
            self.assertEqual(manifest["embedding_field_convention"], "sander_atomwise_12A")
            self.assertEqual(json.loads((water / "window_meta.json").read_text())["mace_energy_origin"],
                             "elemental_offsets_excluded")
            sha = d_prepare.sha256_file(descriptor)
            self.assertEqual(manifest["mace_model_sha256"], sha)
            wdir = outdir / "gas/w04"
            meta = json.loads((wdir / "window_meta.json").read_text())
            self.assertFalse(Path(meta["mace_model"]).is_absolute())
            staged = (wdir / meta["mace_model"]).resolve()
            self.assertEqual(staged.parent, outdir.resolve() / "mace_weights" / sha)
            self.assertEqual(staged.read_bytes(), descriptor.read_bytes())
            archive = staged.with_name("state_dict.npz")
            self.assertEqual(d_prepare.sha256_file(archive), manifest["mace_weights_sha256"])
            self.assertEqual((outdir / "c_mace_weights.py").read_bytes(), (SCRIPTS_DIR / "c_mace_weights.py").read_bytes())

            # Model emle-server removing plugin_path after its module import. The
            # test calculator checks that this copied callback resolves its own adjacent loader.
            (outdir / "c_mace_weights.py").write_text(
                "def load_calculator(path, device, dtype):\n"
                "    assert path.endswith('weights.json') and (device, dtype) == ('cpu', 'float32')\n"
                "    return 'portable'\n"
            )
            probe = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import d_orca_capture
sys.path.pop(0)
class Atoms:
    def get_potential_energy(self):
        assert self.calc == 'portable'
        return 27.211386245988
    def get_forces(self):
        return [[1., -2., 0.]]
os.environ['EMLE_GAS_MACE_MODEL'] = sys.argv[2]
os.environ['EMLE_GAS_DEVICE'] = 'cpu'
os.environ['EMLE_GAS_DTYPE'] = 'float32'
energy, gradient = d_orca_capture.mace_vacuum_backend(Atoms())
assert energy == 1 and abs(gradient[0, 1] - 2 * 0.529177210903 / 27.211386245988) < 1e-15
assert 'mace.calculators' not in sys.modules
"""
            subprocess.run([sys.executable, "-I", "-B", "-c", probe, str(outdir), str(staged)],
                           cwd=wdir, check=True)

    def test_rc_json_validation_guards(self):
        base = json.loads(REAL_RC_JSON.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # Valid real rc.json passes
            info = d_prepare.load_and_validate_rc_json(REAL_RC_JSON)
            self.assertEqual(len(info["centers"]), 46)
            self.assertAlmostEqual(info["k_amber"], 50.0)
            self.assertAlmostEqual(info["k_harmonic"], 100.0)
            self.assertAlmostEqual(info["temperature_K"], 300.0)
            self.assertEqual(info["iat"], [3, 4, 1, 6])
            self.assertEqual(info["rstwt"], [1.0, -1.0])

            # Bad k_amber != 0.5 * k_harmonic
            bad = json.loads(json.dumps(base))
            bad["umbrella"]["force_constant"]["k_amber"] = 100.0
            p = td_path / "bad_k.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(make_stage_e_input.InputError):
                d_prepare.load_and_validate_rc_json(p)

            # Bad coordinate units
            bad = json.loads(json.dumps(base))
            bad["units"] = "nm"
            p = td_path / "bad_unit.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(make_stage_e_input.InputError):
                d_prepare.load_and_validate_rc_json(p)

            # Bad temperature
            bad = json.loads(json.dumps(base))
            bad["umbrella"]["temperature_K"] = -10.0
            p = td_path / "bad_temp.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(make_stage_e_input.InputError):
                d_prepare.load_and_validate_rc_json(p)

            # Missing amber_disang.iat
            bad = json.loads(json.dumps(base))
            bad["amber_disang"]["iat"] = [3, 4]
            p = td_path / "bad_iat.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(make_stage_e_input.InputError):
                d_prepare.load_and_validate_rc_json(p)

    def test_box_qmcut_preflight_check(self):
        rc_info = d_prepare.load_and_validate_rc_json(REAL_RC_JSON)
        # Truncated octahedron a = 31.013149 -> min height = a * sqrt(2/3) = 25.3221 A
        h = d_prepare.triclinic_min_height([31.013149, 31.013149, 31.013149, 109.471219, 109.471219, 109.471219])
        self.assertAlmostEqual(h, 31.013149 * math.sqrt(2.0 / 3.0), places=3)

        # Merged 18 A water box passes qmcut=12.0 A
        chk12_real = d_prepare.check_water_box_qmcut(rc_info, REPO_ROOT / "system" / "water.rst7", qmcut=12.0)
        self.assertTrue(chk12_real["checked"])
        self.assertTrue(chk12_real["passed"])
        self.assertGreater(chk12_real["max_safe_qmcut_A"], 12.0)

        # Legacy 31 A truncated-octahedron box fails qmcut=12.0 A and passes qmcut=9.0 A
        with tempfile.TemporaryDirectory() as td:
            small_rst = Path(td) / "small_31A.rst7"
            lines = (REPO_ROOT / "system" / "gas.rst7").read_text(encoding="utf-8").splitlines()
            lines.append("  31.0131490  31.0131490  31.0131490 109.4712190 109.4712190 109.4712190")
            small_rst.write_text("\n".join(lines) + "\n", encoding="utf-8")

            chk12_small = d_prepare.check_water_box_qmcut(rc_info, small_rst, qmcut=12.0)
            self.assertTrue(chk12_small["checked"])
            self.assertFalse(chk12_small["passed"])
            self.assertLess(chk12_small["max_safe_qmcut_A"], 10.0)

            chk9_small = d_prepare.check_water_box_qmcut(rc_info, small_rst, qmcut=9.0)
            self.assertTrue(chk9_small["passed"])

        # Larger box (a = 45.0 A truncated octahedron -> height 36.74 A) passes qmcut=12.0
        h_big = d_prepare.triclinic_min_height([45.0, 45.0, 45.0, 109.471219, 109.471219, 109.471219])
        self.assertGreater(h_big, 6.5 + 24.0)

    def test_prepare_real_rc_json_and_hygiene(self):
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td) / "run_d1"
            # Strict box check is enabled by default: synthetic legacy 31 A box fails fast at qmcut=12.0
            small_rst = Path(td) / "legacy_31A.rst7"
            lines = (REPO_ROOT / "system" / "gas.rst7").read_text(encoding="utf-8").splitlines()
            lines.append("  31.0131490  31.0131490  31.0131490 109.4712190 109.4712190 109.4712190")
            small_rst.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                d_prepare.prepare(d_prepare.parse_args([
                    "--rc-json", str(REAL_RC_JSON),
                    "--outdir", str(Path(td) / "run_small_fail"),
                    "--phase", "water",
                    "--windows", "4",
                    "--water-rst7", str(small_rst),
                    "--run-id", "d1_small_fail",
                    "--mace-model", "models/stage-c.model",
                ]))
            self.assertIn("QM_CHECK_PERIODIC", str(ctx.exception))

            # Explicit --allow-small-box opt-out warns and succeeds for legacy box testing
            m_small = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(Path(td) / "run_small_ok"),
                "--phase", "water",
                "--windows", "4",
                "--water-rst7", str(small_rst),
                "--run-id", "d1_small_ok",
                "--mace-model", "models/stage-c.model",
                "--allow-small-box",
            ]))
            self.assertFalse(m_small["box_qmcut_check"]["passed"])

            # Default prepare on merged 18 A system/water.rst7 succeeds at qmcut=12.0 without --allow-small-box
            args = d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(outdir),
                "--phase", "both",
                "--run-id", "d1_unit",
                "--mace-model", "models/stage-c.model",
                "--mace-commit", "deadbeef1234",
                "--device", "cuda",
                "--prod-steps", "1000",
                "--dumpave-stride", "5",
                "--capture-stride", "25",
            ])
            manifest = d_prepare.prepare(args)
            self.assertTrue(manifest["box_qmcut_check"]["passed"])
            self.assertEqual(manifest["grid_mode"], "extended")
            self.assertEqual(manifest["n_windows_by_phase"], {"gas": 66, "water": 69})
            self.assertEqual(len(manifest["windows_prepared_by_phase"]["gas"]), 66)
            self.assertEqual(len(manifest["windows_prepared_by_phase"]["water"]), 69)
            self.assertEqual(
                manifest["rc_json_sha256"],
                d_prepare.sha256_file(REAL_RC_JSON),
            )
            self.assertTrue((outdir / "rc.json").is_file())
            self.assertTrue((outdir / "run_window.sh").is_file())
            self.assertTrue((outdir / "d_orca_capture.py").is_file())

            # Verify full per-phase grids exist (66 gas: w00..w65, 69 water: w00..w68)
            for phase, expected_n in (("gas", 66), ("water", 69)):
                dirs = sorted((outdir / phase).glob("w*"))
                self.assertEqual(len(dirs), expected_n)

            # Check w04 (RC0 = -2.1) disang, mdin details, and collision-free ig seeds
            w04_gas = outdir / "gas" / "w04"
            disang = (w04_gas / "disang.rst").read_text(encoding="utf-8")
            self.assertIn("iat=3,4,1,6,", disang)
            self.assertIn("rstwt=1,-1,", disang)
            self.assertIn("r1=-12.1000, r2=-2.1000, r3=-2.1000, r4=7.9000,", disang)
            self.assertIn("rk2=50.0000, rk3=50.0000,", disang)

            gas_eq = (w04_gas / "eq.in").read_text(encoding="utf-8")
            self.assertIn("ig=2030,", gas_eq)  # base 2026 + w=4
            gas_prod = (w04_gas / "prod.in").read_text(encoding="utf-8")
            self.assertIn("ig=12030,", gas_prod)  # base 2026 + 10000*1 + w=4
            self.assertIn("ntb=0, igb=0, cut=999.0,", gas_prod)
            self.assertIn("ntc=1, ntf=1,", gas_prod)
            self.assertIn("qmcut=999.0,", gas_prod)
            self.assertIn("DUMPAVE=rc_prod.dat", gas_prod)
            self.assertIn("irest=0, ntx=1,", gas_prod)

            # Verify zero ig collisions across 69 windows x 200 parts (including eq part=0)
            seeds = {2026 + 10000 * part + w for part in range(201) for w in range(69)}
            self.assertEqual(len(seeds), 201 * 69)

            gas_rst = (w04_gas / "prod_restart.in").read_text(encoding="utf-8")
            self.assertIn("irest=1, ntx=5,", gas_rst)
            self.assertNotIn("tempi=", gas_rst)

            w04_wat = outdir / "water" / "w04"
            wat_prod = (w04_wat / "prod.in").read_text(encoding="utf-8")
            self.assertIn("ntb=1, ntp=0,", wat_prod)  # NVT-only
            self.assertIn("ntc=2, ntf=2, noshakemask=':AVE',", wat_prod)
            self.assertIn("qmcut=12.00,", wat_prod)
            self.assertIn("qmmm_int=1,", wat_prod)
            self.assertIn("adjust_q=0,", wat_prod)
            self.assertIn("qmshake=0,", wat_prod)

            # Verify --ensemble-md npt is explicitly refused (MC barostat extra EXTERN calls)
            outdir_npt = Path(td) / "run_npt"
            with self.assertRaises(ValueError) as npt_ctx:
                d_prepare.prepare(d_prepare.parse_args([
                    "--rc-json", str(REAL_RC_JSON),
                    "--outdir", str(outdir_npt),
                    "--phase", "water",
                    "--windows", "4",
                    "--run-id", "d1_npt",
                    "--ensemble-md", "npt",
                    "--qmcut", "9.0",
                ]))
            self.assertIn("NVT-only", str(npt_ctx.exception))

            # Verify qmcut=9.0 passes strict box check by default without --allow-small-box
            outdir_q9 = Path(td) / "run_q9"
            d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(outdir_q9),
                "--phase", "water",
                "--windows", "4",
                "--run-id", "d1_q9",
                "--qmcut", "9.0",
            ]))
            self.assertTrue((outdir_q9 / "water" / "w04" / "prod.in").is_file())

            # Hygiene check: zero usernames or absolute user-home prefixes in generated files
            user = getpass.getuser()
            home_prefixes = ["/" + "home/", "/" + "Users/"]
            forbidden = home_prefixes + ([user] if len(user) >= 3 else [])
            for fpath in outdir.rglob("*"):
                if fpath.is_file():
                    txt = fpath.read_text(encoding="utf-8", errors="ignore")
                    for bad_tok in forbidden:
                        self.assertNotIn(bad_tok, txt, f"Leaked {bad_tok!r} in {fpath}")

    def test_init_dir_b1_layout_and_fail_fast(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            init_root = td_path / "b1_seeds"
            # Window 4 has prod.rst7 + seed.rst7 (prod.rst7 must take precedence)
            (init_root / "gas" / "w04").mkdir(parents=True)
            (init_root / "gas" / "w04" / "prod.rst7").write_text("p4\n1\n0 0 0\n", encoding="utf-8")
            (init_root / "gas" / "w04" / "seed.rst7").write_text("s4\n1\n0 0 0\n", encoding="utf-8")
            # Window 5 has eq.rst7 + seed.rst7 (eq.rst7 must take precedence)
            (init_root / "gas" / "w05").mkdir(parents=True)
            (init_root / "gas" / "w05" / "eq.rst7").write_text("e5\n1\n0 0 0\n", encoding="utf-8")
            (init_root / "gas" / "w05" / "seed.rst7").write_text("s5\n1\n0 0 0\n", encoding="utf-8")
            # Window 6 has win_gas/w06/seed.rst7
            (init_root / "win_gas" / "w06").mkdir(parents=True)
            (init_root / "win_gas" / "w06" / "seed.rst7").write_text("s6\n1\n0 0 0\n", encoding="utf-8")

            outdir = td_path / "run_b1_ok"
            d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(outdir),
                "--phase", "gas",
                "--windows", "4-6",
                "--run-id", "d1_seeded",
                "--init-dir", str(init_root),
            ]))
            m4 = json.loads((outdir / "gas" / "w04" / "window_meta.json").read_text(encoding="utf-8"))
            m5 = json.loads((outdir / "gas" / "w05" / "window_meta.json").read_text(encoding="utf-8"))
            m6 = json.loads((outdir / "gas" / "w06" / "window_meta.json").read_text(encoding="utf-8"))
            self.assertTrue(m4["init_rst7"].endswith("gas/w04/prod.rst7"))
            self.assertTrue(m5["init_rst7"].endswith("gas/w05/eq.rst7"))
            self.assertTrue(m6["init_rst7"].endswith("win_gas/w06/seed.rst7"))

            # Requesting windows 4-8 when 7 and 8 are missing MUST fail fast listing missing IDs
            outdir_bad = td_path / "run_b1_missing"
            with self.assertRaises(FileNotFoundError) as ctx:
                d_prepare.prepare(d_prepare.parse_args([
                    "--rc-json", str(REAL_RC_JSON),
                    "--outdir", str(outdir_bad),
                    "--phase", "gas",
                    "--windows", "4-8",
                    "--run-id", "d1_missing",
                    "--init-dir", str(init_root),
                ]))
            msg = str(ctx.exception)
            self.assertIn("w07", msg)
            self.assertIn("w08", msg)
            self.assertFalse(outdir_bad.exists())

    def test_netcdf_and_ascii_rst7_inspection_and_b1_init_dir(self):
        def write_nc_rst7(path: Path, coords: np.ndarray, velocities=None, cell_lengths=None, cell_angles=None, version: int = 2):
            path.parent.mkdir(parents=True, exist_ok=True)
            with netcdf_file(str(path), "w", version=version) as nc:
                nc.Conventions = "AMBERRESTART"
                nc.ConventionVersion = "1.0"
                nc.createDimension("atom", coords.shape[0])
                nc.createDimension("spatial", 3)
                v_c = nc.createVariable("coordinates", "d", ("atom", "spatial"))
                v_c[:] = np.asarray(coords, dtype=np.float64)
                if velocities is not None:
                    v_v = nc.createVariable("velocities", "d", ("atom", "spatial"))
                    v_v[:] = np.asarray(velocities, dtype=np.float64)
                if cell_lengths is not None and cell_angles is not None:
                    nc.createDimension("cell_spatial", 3)
                    nc.createDimension("cell_angular", 3)
                    v_l = nc.createVariable("cell_lengths", "d", ("cell_spatial",))
                    v_l[:] = np.asarray(cell_lengths, dtype=np.float64)
                    v_a = nc.createVariable("cell_angles", "d", ("cell_angular",))
                    v_a[:] = np.asarray(cell_angles, dtype=np.float64)

        _, base_pos = _load_reactant_geom()
        expected_span = float(np.max(base_pos.max(axis=0) - base_pos.min(axis=0)))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            init_root = td_path / "b1_netcdf_seeds"

            # Gas NetCDF CDF\x02 restarts (with and without velocities, no periodic box)
            gas_prod_nc = init_root / "gas" / "w04" / "prod.rst7"
            gas_min_nc = td_path / "gas_min_nc.rst7"
            write_nc_rst7(gas_prod_nc, base_pos, velocities=np.zeros_like(base_pos), version=2)
            write_nc_rst7(gas_min_nc, base_pos, velocities=None, version=1)

            self.assertEqual(gas_prod_nc.read_bytes()[:4], b"CDF\x02")
            self.assertEqual(gas_min_nc.read_bytes()[:4], b"CDF\x01")
            self.assertTrue(d_prepare.is_netcdf_rst7(gas_prod_nc))
            self.assertTrue(d_prepare.is_netcdf_rst7(gas_min_nc))

            g_span, g_box = d_prepare.inspect_rst7_box_and_solute(gas_prod_nc, 14)
            self.assertAlmostEqual(g_span, expected_span, places=5)
            self.assertIsNone(g_box)
            self.assertTrue(d_prepare.rst7_has_velocities(gas_prod_nc))
            self.assertFalse(d_prepare.rst7_has_velocities(gas_min_nc))

            # Water NetCDF CDF\x02 restart with large 18 A-buffer truncated octahedron box + velocities
            wat_coords = np.vstack([base_pos, np.array([[10.0, 10.0, 10.0], [10.9, 10.0, 10.0], [9.7, 10.9, 10.0]])])
            big_lengths = [44.086, 44.086, 44.086]
            oct_angles = [109.471219, 109.471219, 109.471219]
            wat_prod_nc = init_root / "water" / "w04" / "prod.rst7"
            write_nc_rst7(
                wat_prod_nc, wat_coords,
                velocities=np.zeros_like(wat_coords),
                cell_lengths=big_lengths,
                cell_angles=oct_angles,
                version=2,
            )
            self.assertEqual(wat_prod_nc.read_bytes()[:4], b"CDF\x02")
            w_span, w_box = d_prepare.inspect_rst7_box_and_solute(wat_prod_nc, 14)
            self.assertAlmostEqual(w_span, expected_span, places=5)
            self.assertEqual(len(w_box), 6)
            for got, exp in zip(w_box, big_lengths + oct_angles):
                self.assertAlmostEqual(got, exp, places=5)
            self.assertTrue(d_prepare.rst7_has_velocities(wat_prod_nc))

            # Alongside ASCII .rst7 (Stage A gas.rst7 has no velocities; equilibrated water.rst7 has velocities + box)
            self.assertFalse(d_prepare.is_netcdf_rst7(REPO_ROOT / "system" / "gas.rst7"))
            self.assertFalse(d_prepare.is_netcdf_rst7(REPO_ROOT / "system" / "water.rst7"))
            self.assertFalse(d_prepare.rst7_has_velocities(REPO_ROOT / "system" / "gas.rst7"))
            self.assertTrue(d_prepare.rst7_has_velocities(REPO_ROOT / "system" / "water.rst7"))
            asc_g_span, asc_g_box = d_prepare.inspect_rst7_box_and_solute(REPO_ROOT / "system" / "gas.rst7", 14)
            self.assertGreater(asc_g_span, 3.0)
            self.assertIsNone(asc_g_box)
            asc_w_span, asc_w_box = d_prepare.inspect_rst7_box_and_solute(REPO_ROOT / "system" / "water.rst7", 14)
            self.assertGreater(asc_w_span, 3.0)
            self.assertEqual(len(asc_w_box), 6)

            # ASCII gas restart WITH velocities (even natoms=14 -> 6 floats on last velocity line must NOT look like a box)
            asc_gas_vel = td_path / "gas_vel.rst7"
            gas_lines = (REPO_ROOT / "system" / "gas.rst7").read_text(encoding="utf-8").splitlines()
            vel_lines = [f"{1.0:12.7f}{2.0:12.7f}{3.0:12.7f}{4.0:12.7f}{5.0:12.7f}{6.0:12.7f}" for _ in range(7)]
            asc_gas_vel.write_text("\n".join(gas_lines[:9] + vel_lines) + "\n", encoding="utf-8")
            self.assertTrue(d_prepare.rst7_has_velocities(asc_gas_vel))
            _, asc_gv_box = d_prepare.inspect_rst7_box_and_solute(asc_gas_vel, 14)
            self.assertIsNone(asc_gv_box)

            # End-to-end d_prepare.py --init-dir for BOTH gas and water using real NetCDF B1 prod.rst7!
            outdir_ok = td_path / "run_b1_nc_ok"
            manifest = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(outdir_ok),
                "--phase", "both",
                "--windows", "4",
                "--run-id", "d1_nc_b1",
                "--qmcut", "12.0",
                "--init-dir", str(init_root),
            ]))
            self.assertTrue(manifest["box_qmcut_check"]["checked"])
            self.assertTrue(manifest["box_qmcut_check"]["passed"])
            self.assertEqual(manifest["box_qmcut_check"]["box_source"], "prod.rst7")
            self.assertAlmostEqual(
                manifest["box_qmcut_check"]["min_box_height_A"],
                44.086 * math.sqrt(2.0 / 3.0),
                places=2,
            )

            # Small-box NetCDF water/w04/prod.rst7 must still trigger strict QM_CHECK_PERIODIC failure
            small_root = td_path / "b1_netcdf_small"
            write_nc_rst7(
                small_root / "water" / "w04" / "prod.rst7",
                wat_coords,
                velocities=np.zeros_like(wat_coords),
                cell_lengths=[31.013149, 31.013149, 31.013149],
                cell_angles=oct_angles,
                version=2,
            )
            with self.assertRaises(ValueError) as ctx:
                d_prepare.prepare(d_prepare.parse_args([
                    "--rc-json", str(REAL_RC_JSON),
                    "--outdir", str(td_path / "run_b1_nc_small"),
                    "--phase", "water",
                    "--windows", "4",
                    "--run-id", "d1_nc_small",
                    "--qmcut", "12.0",
                    "--init-dir", str(small_root),
                ]))
            self.assertIn("QM_CHECK_PERIODIC", str(ctx.exception))

    def test_sum_wall_disang_generation_and_opt_out(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Default sum wall (--sum-wall-margin 5.6, --sum-wall-k 50.0, --sum-wall-width 1.0)
            out_def = td_path / "run_wall_default"
            m_def = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(out_def),
                "--phase", "gas",
                "--windows", "0,21,25,45",
                "--run-id", "d1_wall_def",
                "--mace-model", "models/stage-c.model",
            ]))
            self.assertTrue(m_def["sum_wall_enabled"])
            self.assertAlmostEqual(m_def["sum_wall_margin_A"], 5.6, places=6)
            self.assertAlmostEqual(m_def["sum_wall_k_amber"], 50.0, places=6)
            self.assertAlmostEqual(m_def["sum_wall_width_A"], 1.0, places=6)
            self.assertEqual(len(m_def["sum_wall_r3_per_window"]), 46)

            expected = {
                0: (-2.5, 8.1, 9.1),
                21: (-0.4, 6.0, 7.0),
                25: (0.0, 5.6, 6.6),
                45: (2.0, 7.6, 8.6),
            }
            for w, (rc0, exp_r3, exp_r4) in expected.items():
                self.assertAlmostEqual(m_def["sum_wall_r3_per_window"][w], exp_r3, places=6)
                wdir = out_def / "gas" / f"w{w:02d}"
                disang = (wdir / "disang.rst").read_text(encoding="utf-8")
                self.assertEqual(disang.count("&rst"), 2)
                self.assertIn("iat=3,4,1,6,", disang)
                self.assertIn("rstwt=1.0,1.0,", disang)
                self.assertIn(f"r1=0.0, r2=0.0, r3={exp_r3:.6f}, r4={exp_r4:.6f},", disang)
                self.assertIn("rk2=0.0, rk3=50.000000,", disang)
                self.assertIn("&end", disang)

                wmeta = json.loads((wdir / "window_meta.json").read_text(encoding="utf-8"))
                self.assertTrue(wmeta["sum_wall_enabled"])
                self.assertAlmostEqual(wmeta["rc0_A"], rc0, places=6)
                self.assertAlmostEqual(wmeta["sum_wall_r3_A"], exp_r3, places=6)
                self.assertAlmostEqual(wmeta["sum_wall_r4_A"], exp_r4, places=6)
                self.assertAlmostEqual(wmeta["sum_wall_k_amber"], 50.0, places=6)

            # 2. Custom sum wall parameters
            out_cust = td_path / "run_wall_custom"
            m_cust = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(out_cust),
                "--phase", "gas",
                "--windows", "21",
                "--run-id", "d1_wall_cust",
                "--sum-wall-margin", "4.5",
                "--sum-wall-k", "25.0",
                "--sum-wall-width", "1.5",
            ]))
            self.assertAlmostEqual(m_cust["sum_wall_margin_A"], 4.5, places=6)
            self.assertAlmostEqual(m_cust["sum_wall_k_amber"], 25.0, places=6)
            self.assertAlmostEqual(m_cust["sum_wall_width_A"], 1.5, places=6)
            disang_c = (out_cust / "gas" / "w21" / "disang.rst").read_text(encoding="utf-8")
            self.assertIn("r1=0.0, r2=0.0, r3=4.900000, r4=6.400000,", disang_c)
            self.assertIn("rk2=0.0, rk3=25.000000,", disang_c)

            # 3. --no-sum-wall omits second &rst block and records sum_wall_enabled=False
            out_off = td_path / "run_wall_off"
            m_off = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(out_off),
                "--phase", "gas",
                "--windows", "21",
                "--run-id", "d1_wall_off",
                "--no-sum-wall",
            ]))
            self.assertFalse(m_off["sum_wall_enabled"])
            self.assertIsNone(m_off["sum_wall_margin_A"])
            self.assertIsNone(m_off["sum_wall_k_amber"])
            self.assertIsNone(m_off["sum_wall_width_A"])
            self.assertIsNone(m_off["sum_wall_r3_per_window"])
            disang_off = (out_off / "gas" / "w21" / "disang.rst").read_text(encoding="utf-8")
            self.assertEqual(disang_off.count("&rst"), 1)
            self.assertNotIn("rstwt=1.0,1.0,", disang_off)
            wmeta_off = json.loads((out_off / "gas" / "w21" / "window_meta.json").read_text(encoding="utf-8"))
            self.assertFalse(wmeta_off["sum_wall_enabled"])
            self.assertIsNone(wmeta_off["sum_wall_r3_A"])
            self.assertIsNone(wmeta_off["sum_wall_r4_A"])
            self.assertIsNone(wmeta_off["sum_wall_k_amber"])

            # 4. Invalid non-positive sum-wall parameters fail fast when enabled
            for bad_flag, bad_val in (
                ("--sum-wall-margin", "0.0"),
                ("--sum-wall-margin", "-1.0"),
                ("--sum-wall-k", "0.0"),
                ("--sum-wall-width", "-0.5"),
            ):
                with self.assertRaises(ValueError):
                    d_prepare.prepare(d_prepare.parse_args([
                        "--rc-json", str(REAL_RC_JSON),
                        "--outdir", str(td_path / f"run_bad_{bad_flag}_{bad_val}"),
                        "--phase", "gas",
                        "--windows", "21",
                        "--run-id", "d1_wall_bad",
                        bad_flag, bad_val,
                    ]))

    def test_reprepare_refuses_modified_disang_with_completed_parts(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            outdir = td_path / "run_reprep"
            base_argv = [
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(outdir),
                "--phase", "gas",
                "--windows", "21,25",
                "--run-id", "d1_reprep",
                "--mace-model", "models/stage-c.model",
            ]
            d_prepare.prepare(d_prepare.parse_args(base_argv))

            w21 = outdir / "gas" / "w21"
            disang_sha_21 = d_prepare.sha256_file(w21 / "disang.rst")
            (w21 / "part01_done.json").write_text(
                json.dumps({
                    "part": 1,
                    "status": "completed",
                    "disang_sha256": disang_sha_21,
                }, indent=2) + "\n",
                encoding="utf-8",
            )

            orig_manifest = (outdir / "run_manifest.json").read_bytes()
            orig_wmeta_21 = (w21 / "window_meta.json").read_bytes()
            orig_disang_21 = (w21 / "disang.rst").read_bytes()
            orig_wmeta_25 = (outdir / "gas" / "w25" / "window_meta.json").read_bytes()
            orig_disang_25 = (outdir / "gas" / "w25" / "disang.rst").read_bytes()

            # Mutating wall/restraint settings in place MUST raise ValueError and touch ZERO files
            for extra_args in (
                ["--no-sum-wall"],
                ["--sum-wall-k", "25.0"],
                ["--sum-wall-width", "1.5"],
                ["--sum-wall-margin", "4.8"],
            ):
                with self.assertRaises(ValueError) as ctx:
                    d_prepare.prepare(d_prepare.parse_args(base_argv + extra_args))
                msg = str(ctx.exception)
                self.assertIn("fresh --outdir", msg)
                self.assertIn("--run-id", msg)
                self.assertEqual((outdir / "run_manifest.json").read_bytes(), orig_manifest)
                self.assertEqual((w21 / "window_meta.json").read_bytes(), orig_wmeta_21)
                self.assertEqual((w21 / "disang.rst").read_bytes(), orig_disang_21)
                self.assertEqual((outdir / "gas" / "w25" / "window_meta.json").read_bytes(), orig_wmeta_25)
                self.assertEqual((outdir / "gas" / "w25" / "disang.rst").read_bytes(), orig_disang_25)

            # Modified rc.json force constant is also refused without modifying any files
            alt_rc = td_path / "alt_rc.json"
            rc_data = json.loads(REAL_RC_JSON.read_text(encoding="utf-8"))
            rc_data["umbrella"]["force_constant"]["k_harmonic"] = 120.0
            rc_data["umbrella"]["force_constant"]["k_amber"] = 60.0
            rc_data["umbrella"]["extension"]["k_harmonic"] = 120.0
            rc_data["umbrella"]["extension"]["k_amber"] = 60.0
            alt_rc.write_text(json.dumps(rc_data, indent=2), encoding="utf-8")
            alt_argv = [
                "--rc-json", str(alt_rc),
                "--outdir", str(outdir),
                "--phase", "gas",
                "--windows", "21,25",
                "--run-id", "d1_reprep",
                "--mace-model", "models/stage-c.model",
            ]
            with self.assertRaises(ValueError) as ctx_k:
                d_prepare.prepare(d_prepare.parse_args(alt_argv))
            self.assertIn("fresh --outdir", str(ctx_k.exception))
            self.assertEqual((outdir / "run_manifest.json").read_bytes(), orig_manifest)
            self.assertEqual((w21 / "disang.rst").read_bytes(), orig_disang_21)

            # Re-preparing with identical disang.rst remains allowed
            m_same = d_prepare.prepare(d_prepare.parse_args(base_argv))
            self.assertTrue(m_same["sum_wall_enabled"])
            self.assertEqual((w21 / "disang.rst").read_bytes(), orig_disang_21)

            # eq_done.json alone (without part*_done.json) also blocks modified re-prepare
            (w21 / "part01_done.json").unlink()
            (w21 / "eq_done.json").write_text(
                json.dumps({"status": "completed", "disang_sha256": disang_sha_21}, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                d_prepare.prepare(d_prepare.parse_args(base_argv + ["--no-sum-wall"]))
            self.assertEqual((outdir / "run_manifest.json").read_bytes(), orig_manifest)
            self.assertEqual((w21 / "disang.rst").read_bytes(), orig_disang_21)

            # min_done.json alone (interrupted after minimization) also blocks modified re-prepare
            (w21 / "eq_done.json").unlink()
            (w21 / "min_done.json").write_text(
                json.dumps({"status": "completed", "disang_sha256": disang_sha_21}, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx_min:
                d_prepare.prepare(d_prepare.parse_args(base_argv + ["--no-sum-wall"]))
            self.assertIn("min_done.json", str(ctx_min.exception))
            self.assertEqual((outdir / "run_manifest.json").read_bytes(), orig_manifest)
            self.assertEqual((w21 / "disang.rst").read_bytes(), orig_disang_21)

            # Marker with missing disang_sha256 (unknown provenance) must ALSO be refused even on same args
            (w21 / "min_done.json").write_text(
                json.dumps({"status": "completed"}, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx_unk:
                d_prepare.prepare(d_prepare.parse_args(base_argv))
            self.assertIn("missing disang_sha256", str(ctx_unk.exception))
            self.assertEqual((w21 / "disang.rst").read_bytes(), orig_disang_21)

            # Fresh prepare writes canonical LF bytes matching sha256; resuming a matching CRLF run
            # preserves the original CRLF bytes and matching disang_sha256 verbatim.
            self.assertNotIn(b"\r\n", orig_disang_21)
            crlf_bytes = orig_disang_21.replace(b"\n", b"\r\n")
            crlf_sha = hashlib.sha256(crlf_bytes).hexdigest()
            (w21 / "disang.rst").write_bytes(crlf_bytes)
            (w21 / "min_done.json").write_text(
                json.dumps({"status": "completed", "disang_sha256": crlf_sha}, indent=2) + "\n",
                encoding="utf-8",
            )
            d_prepare.prepare(d_prepare.parse_args(base_argv))
            self.assertEqual((w21 / "disang.rst").read_bytes(), crlf_bytes)
            self.assertEqual(d_prepare.sha256_file(w21 / "disang.rst"), crlf_sha)

            # Mutating wall params on a CRLF run is still refused and leaves CRLF bytes untouched
            with self.assertRaises(ValueError):
                d_prepare.prepare(d_prepare.parse_args(base_argv + ["--no-sum-wall"]))
            self.assertEqual((w21 / "disang.rst").read_bytes(), crlf_bytes)

            # Re-prepare provenance & CRLF guard also applies to extension windows (e.g. gas w46)
            ext_out = td_path / "run_reprep_ext"
            ext_argv = [
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(ext_out),
                "--phase", "gas",
                "--windows", "46,65",
                "--run-id", "d2_reprep_ext",
                "--mace-model", "models/stage-c.model",
            ]
            d_prepare.prepare(d_prepare.parse_args(ext_argv))
            w46 = ext_out / "gas" / "w46"
            orig_d46 = (w46 / "disang.rst").read_bytes()
            crlf_d46 = orig_d46.replace(b"\n", b"\r\n")
            crlf_sha46 = hashlib.sha256(crlf_d46).hexdigest()
            (w46 / "disang.rst").write_bytes(crlf_d46)
            (w46 / "part01_done.json").write_text(
                json.dumps({"part": 1, "status": "completed", "disang_sha256": crlf_sha46}, indent=2) + "\n",
                encoding="utf-8",
            )
            d_prepare.prepare(d_prepare.parse_args(ext_argv))
            self.assertEqual((w46 / "disang.rst").read_bytes(), crlf_d46)
            with self.assertRaises(ValueError):
                d_prepare.prepare(d_prepare.parse_args(ext_argv + ["--no-sum-wall"]))
            self.assertEqual((w46 / "disang.rst").read_bytes(), crlf_d46)

    def test_extension_rc_validation_and_prepare(self):
        info = d_prepare.load_and_validate_rc_json(REAL_RC_JSON)
        self.assertEqual(len(info["base_centers"]), 46)
        self.assertIsNotNone(info["extension"])
        self.assertEqual(len(info["centers_by_phase"]["gas"]), 66)
        self.assertEqual(len(info["centers_by_phase"]["water"]), 69)
        self.assertAlmostEqual(float(info["centers_by_phase"]["gas"][46]), -2.6, places=6)
        self.assertAlmostEqual(float(info["centers_by_phase"]["gas"][65]), -4.5, places=6)
        self.assertAlmostEqual(float(info["centers_by_phase"]["water"][68]), -4.8, places=6)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # 1. Gas accepts 46-65 and 0-65, rejects 66 / 68 / 46-68
            m_g_ext = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "gas_46_65"),
                "--phase", "gas", "--windows", "46-65", "--run-id", "d2_gas_ext",
            ]))
            self.assertEqual(m_g_ext["grid_mode"], "extended")
            self.assertEqual(m_g_ext["n_windows_total"], 66)
            self.assertEqual(m_g_ext["windows_prepared"], list(range(46, 66)))
            self.assertEqual(len(m_g_ext["sum_wall_r3_per_window"]), 66)
            self.assertAlmostEqual(m_g_ext["sum_wall_r3_per_window"][46], 8.2, places=6)
            self.assertAlmostEqual(m_g_ext["sum_wall_r3_per_window"][65], 10.1, places=6)
            w46_disang = (td_path / "gas_46_65" / "gas" / "w46" / "disang.rst").read_text(encoding="utf-8")
            self.assertIn("r2=-2.6000, r3=-2.6000", w46_disang)
            self.assertIn("r1=0.0, r2=0.0, r3=8.200000, r4=9.200000,", w46_disang)
            w65_disang = (td_path / "gas_46_65" / "gas" / "w65" / "disang.rst").read_text(encoding="utf-8")
            self.assertIn("r2=-4.5000, r3=-4.5000", w65_disang)
            self.assertIn("r1=0.0, r2=0.0, r3=10.100000, r4=11.100000,", w65_disang)

            m_g_full = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "gas_0_65"),
                "--phase", "gas", "--windows", "0-65", "--run-id", "d2_gas_full",
            ]))
            self.assertEqual(m_g_full["n_windows_total"], 66)
            self.assertEqual(len(m_g_full["windows_prepared"]), 66)

            for bad_spec in ("66", "68", "46-68"):
                with self.assertRaises(ValueError) as ctx:
                    d_prepare.prepare(d_prepare.parse_args([
                        "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / f"gas_bad_{bad_spec}"),
                        "--phase", "gas", "--windows", bad_spec, "--run-id", "d2_gas_bad",
                    ]))
                self.assertIn("gas", str(ctx.exception))

            # 2. Water accepts 46-68 and 0-68, rejects 69
            m_w_ext = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "wat_46_68"),
                "--phase", "water", "--windows", "46-68", "--run-id", "d2_wat_ext",
            ]))
            self.assertEqual(m_w_ext["grid_mode"], "extended")
            self.assertEqual(m_w_ext["n_windows_total"], 69)
            self.assertEqual(m_w_ext["windows_prepared"], list(range(46, 69)))
            self.assertAlmostEqual(m_w_ext["sum_wall_r3_per_window"][68], 10.4, places=6)

            m_w_full = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "wat_0_68"),
                "--phase", "water", "--windows", "0-68", "--run-id", "d2_wat_full",
            ]))
            self.assertEqual(m_w_full["n_windows_total"], 69)
            self.assertEqual(len(m_w_full["windows_prepared"]), 69)

            with self.assertRaises(ValueError) as ctx_w69:
                d_prepare.prepare(d_prepare.parse_args([
                    "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "wat_bad_69"),
                    "--phase", "water", "--windows", "69", "--run-id", "d2_wat_bad",
                ]))
            self.assertIn("69", str(ctx_w69.exception))
            self.assertIn("water", str(ctx_w69.exception))

            # 3. --windows base prepares 46 windows; --windows extension prepares 20 (gas) / 23 (water)
            m_base_both = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "both_base"),
                "--phase", "both", "--windows", "base", "--run-id", "d2_base",
            ]))
            self.assertEqual(m_base_both["grid_mode"], "base")
            self.assertEqual(m_base_both["n_windows_total"], 46)
            self.assertEqual(m_base_both["windows_prepared"], list(range(46)))
            self.assertEqual(len(m_base_both["sum_wall_r3_per_window"]), 46)
            for ph in ("gas", "water"):
                self.assertEqual(len(list((td_path / "both_base" / ph).glob("w*"))), 46)

            m_ext_gas = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "gas_kw_ext"),
                "--phase", "gas", "--windows", "extension", "--run-id", "d2_kw_g",
            ]))
            self.assertEqual(m_ext_gas["windows_prepared"], list(range(46, 66)))
            self.assertEqual(m_ext_gas["n_windows_total"], 66)

            m_ext_wat = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "wat_kw_ext"),
                "--phase", "water", "--windows", "extension", "--run-id", "d2_kw_w",
            ]))
            self.assertEqual(m_ext_wat["windows_prepared"], list(range(46, 69)))
            self.assertEqual(m_ext_wat["n_windows_total"], 69)

            # --phase both --windows all prepares 66 gas and 69 water; --phase both --windows 46-68 rejected
            m_both_all = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "both_all"),
                "--phase", "both", "--windows", "all", "--run-id", "d2_both_all",
            ]))
            self.assertEqual(m_both_all["n_windows_by_phase"], {"gas": 66, "water": 69})
            self.assertIsNone(m_both_all["n_windows_total"])
            self.assertIsNone(m_both_all["windows_prepared"])
            self.assertIsNone(m_both_all["sum_wall_r3_per_window"])
            self.assertEqual(len(m_both_all["windows_prepared_by_phase"]["gas"]), 66)
            self.assertEqual(len(m_both_all["windows_prepared_by_phase"]["water"]), 69)
            self.assertEqual(len(m_both_all["sum_wall_r3_by_phase"]["gas"]), 66)
            self.assertEqual(len(m_both_all["sum_wall_r3_by_phase"]["water"]), 69)
            self.assertEqual(len(list((td_path / "both_all" / "gas").glob("w*"))), 66)
            self.assertEqual(len(list((td_path / "both_all" / "water").glob("w*"))), 69)
            # CLI main() handles --phase both --windows all (where windows_prepared is None) cleanly
            self.assertEqual(
                d_prepare.main([
                    "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "both_all_cli"),
                    "--phase", "both", "--windows", "all", "--run-id", "d2_both_cli",
                ]),
                0,
            )

            with self.assertRaises(ValueError):
                d_prepare.prepare(d_prepare.parse_args([
                    "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "both_bad_68"),
                    "--phase", "both", "--windows", "46-68", "--run-id", "d2_both_bad",
                ]))

            # 4. --init-dir works for extension windows w46..w65 and fails fast if missing
            seed_root = td_path / "b1_ext_seeds"
            for w in (46, 65):
                d = seed_root / "gas" / f"w{w:02d}"
                d.mkdir(parents=True)
                (d / "prod.rst7").write_text("ext\n1\n0 0 0\n", encoding="utf-8")
            d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON), "--outdir", str(td_path / "gas_ext_seeded"),
                "--phase", "gas", "--windows", "46,65", "--run-id", "d2_ext_seeded",
                "--init-dir", str(seed_root),
            ]))
            m65 = json.loads((td_path / "gas_ext_seeded" / "gas" / "w65" / "window_meta.json").read_text(encoding="utf-8"))
            self.assertTrue(m65["init_rst7"].endswith("gas/w65/prod.rst7"))
            self.assertAlmostEqual(m65["rc0_A"], -4.5, places=6)
            self.assertAlmostEqual(m65["sum_wall_r3_A"], 10.1, places=6)

            # 5. rc.json without umbrella.extension still works for base/all, errors on --windows extension
            raw_base_only = json.loads(REAL_RC_JSON.read_text(encoding="utf-8"))
            raw_base_only["umbrella"].pop("extension")
            rc_no_ext = td_path / "rc_no_ext.json"
            rc_no_ext.write_text(json.dumps(raw_base_only), encoding="utf-8")
            m_no_ext = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(rc_no_ext), "--outdir", str(td_path / "no_ext_all"),
                "--phase", "gas", "--windows", "all", "--run-id", "d2_no_ext",
            ]))
            self.assertEqual(m_no_ext["grid_mode"], "base")
            self.assertEqual(m_no_ext["n_windows_total"], 46)
            with self.assertRaises(ValueError):
                d_prepare.prepare(d_prepare.parse_args([
                    "--rc-json", str(rc_no_ext), "--outdir", str(td_path / "no_ext_fail"),
                    "--phase", "gas", "--windows", "extension", "--run-id", "d2_no_ext_f",
                ]))

            # 6. Invalid umbrella.extension blocks are strictly rejected
            src = json.loads(REAL_RC_JSON.read_text(encoding="utf-8"))
            bad_cases = [
                ("missing_phases", lambda e: e.pop("phases")),
                ("overlap_base_id", lambda e: e["window_ids"].__setitem__(0, 45)),
                ("duplicate_id", lambda e: e["window_ids"].__setitem__(1, 46)),
                ("non_contiguous_id", lambda e: e["window_ids"].__setitem__(-1, 70)),
                ("len_mismatch", lambda e: e["centers"].pop()),
                ("dup_base_center", lambda e: e["centers"].__setitem__(0, -2.5)),
                ("dup_ext_center", lambda e: e["centers"].__setitem__(1, -2.6)),
                ("nan_center", lambda e: e["centers"].__setitem__(0, float("nan"))),
                ("bad_k_amber", lambda e: e.__setitem__("k_amber", 40.0)),
                ("bad_k_harmonic", lambda e: e.__setitem__("k_harmonic", 80.0)),
                ("bad_k_both_diff", lambda e: (e.__setitem__("k_amber", 40.0), e.__setitem__("k_harmonic", 80.0))),
                ("phase_id_out_of_range", lambda e: e["phases"]["gas"].append(99)),
                ("phase_id_dup", lambda e: e["phases"]["gas"].append(46)),
                ("phase_id_non_contiguous", lambda e: e["phases"].__setitem__("gas", [46, 48])),
            ]
            for label, mut in bad_cases:
                r = json.loads(json.dumps(src))
                mut(r["umbrella"]["extension"])
                p = td_path / f"bad_ext_{label}.json"
                p.write_text(json.dumps(r), encoding="utf-8")
                with self.assertRaises(make_stage_e_input.InputError, msg=f"Expected rejection for {label}"):
                    d_prepare.load_and_validate_rc_json(p)


class TestStageDOrcaCapture(unittest.TestCase):
    def test_step_alignment_and_lossless_capture(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Mock real orca client that writes orc_job.engrad and orc_job.pcgrad
            real_orca = td_path / "real_orca"
            real_orca.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "from pathlib import Path\n"
                "inp = Path(sys.argv[1])\n"
                "stem = inp.stem\n"
                "Path(f'{stem}.engrad').write_text('# The current total energy in Eh\\n#\\n -0.042000000000\\n')\n"
                "if Path('ptchrg.xyz').exists():\n"
                "    Path(f'{stem}.pcgrad').write_text('2\\n 0.0 0.0 0.0\\n 0.0 0.0 0.0\\n')\n",
                encoding="utf-8",
            )
            real_orca.chmod(real_orca.stat().st_mode | stat.S_IXUSR)

            workdir = td_path / "work"
            workdir.mkdir()
            (workdir / "orc_job.inp").write_text(
                '! EnGrad\n%pointcharges "ptchrg.xyz"\n*xyzfile 0 1 inpfile.xyz\n',
                encoding="utf-8",
            )
            (workdir / "inpfile.xyz").write_text("2\n\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", encoding="utf-8")
            (workdir / "ptchrg.xyz").write_text("2\n\n-0.5 2.0 0.0 0.0\n0.5 3.0 0.0 0.0\n", encoding="utf-8")

            # Case 1: irest=0 (EMLE_CAPTURE_SKIP_FIRST=1), stride=2, 5 calls (startup + 4 MD steps)
            cap_dir1 = td_path / "cap1"
            state1 = td_path / "state1.txt"
            env = os.environ.copy()
            env.update({
                "EMLE_REAL_ORCA": str(real_orca),
                "EMLE_CAPTURE_ACTIVE": "1",
                "EMLE_CAPTURE_STATE": str(state1),
                "EMLE_CAPTURE_DIR": str(cap_dir1),
                "EMLE_CAPTURE_STRIDE": "2",
                "EMLE_CAPTURE_SKIP_FIRST": "1",
                "EMLE_CAPTURE_STEP_OFFSET": "0",
                "EMLE_CAPTURE_DT_PS": "0.001",
                "EMLE_CAPTURE_PART": "1",
            })
            for _ in range(5):
                res = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "d_orca_capture.py"), "orc_job.inp"],
                    cwd=workdir, env=env, check=True,
                )
                self.assertEqual(res.returncode, 0)

            # Calls: 0 (skipped), 1 -> md_step 0 (captured), 2 -> md_step 1 (skip),
            #        3 -> md_step 2 (captured), 4 -> md_step 3 (skip)
            captured = sorted(p.name for p in cap_dir1.iterdir())
            self.assertEqual(captured, ["step_000000", "step_000002"])
            meta0 = json.loads((cap_dir1 / "step_000000" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta0["status"], "ok")
            self.assertEqual(meta0["call_index"], 1)
            self.assertEqual(meta0["md_step"], 0)
            self.assertEqual(meta0["n_mm_sites"], 2)
            self.assertAlmostEqual(meta0["server_energy_Eh"], -0.042)
            for fname in ("orc_job.inp", "inpfile.xyz", "ptchrg.xyz", "orc_job.engrad", "orc_job.pcgrad"):
                self.assertTrue((cap_dir1 / "step_000000" / fname).is_file())

            # Case 2: irest=1 restart (EMLE_CAPTURE_SKIP_FIRST=0), step_offset=100, part=2
            cap_dir2 = td_path / "cap2"
            state2 = td_path / "state2.txt"
            env.update({
                "EMLE_CAPTURE_STATE": str(state2),
                "EMLE_CAPTURE_DIR": str(cap_dir2),
                "EMLE_CAPTURE_SKIP_FIRST": "0",
                "EMLE_CAPTURE_STEP_OFFSET": "100",
                "EMLE_CAPTURE_PART": "2",
            })
            for _ in range(3):
                subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "d_orca_capture.py"), "orc_job.inp"],
                    cwd=workdir, env=env, check=True,
                )
            captured2 = sorted(p.name for p in cap_dir2.iterdir())
            self.assertEqual(captured2, ["step_000100", "step_000102"])

    def test_strict_engrad_stale_force_and_energy_hole_guards(self):
        """#102 guards 2-3 in the shim: stale engrad/pcgrad never survive a failed call; QM energy holes fail."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            workdir = td_path / "work"
            workdir.mkdir()
            (workdir / "orc_job.inp").write_text(
                '! EnGrad\n%pointcharges "ptchrg.xyz"\n*xyzfile 0 1 inpfile.xyz\n', encoding="utf-8")
            (workdir / "inpfile.xyz").write_text("2\n\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", encoding="utf-8")
            (workdir / "ptchrg.xyz").write_text("1\n\n-0.5 2.0 0.0 0.0\n", encoding="utf-8")

            def client(name, body):
                f = td_path / name
                f.write_text("#!/usr/bin/env python3\nimport os, sys\nfrom pathlib import Path\n" + body, encoding="utf-8")
                f.chmod(f.stat().st_mode | stat.S_IXUSR)
                return f

            # Reads its energy from ENERGY_FILE so one client can play a normal run and a hole
            good = client("good_orca",
                          "e = Path(os.environ['ENERGY_FILE']).read_text().strip()\n"
                          "Path('orc_job.engrad').write_text(f'# The current total energy in Eh\\n#\\n {e}\\n')\n"
                          "Path('orc_job.pcgrad').write_text('1\\n 0.0 0.0 0.0\\n')\n")
            silent = client("silent_orca", "sys.exit(0)\n")  # emle-server failure: exit 0, writes nothing
            no_pc = client("nopc_orca",
                           "Path('orc_job.engrad').write_text('# The current total energy in Eh\\n#\\n -1.0\\n')\n")
            energy_file = td_path / "energy.txt"
            energy_file.write_text("-270.4000\n", encoding="utf-8")
            ref_file = td_path / "w18" / "qm_energy_ref.txt"
            ref_file.parent.mkdir()

            def run(real, active="0", extra=None):
                env = os.environ.copy()
                env.update({
                    "EMLE_REAL_ORCA": str(real), "EMLE_CAPTURE_ACTIVE": active,
                    "EMLE_CAPTURE_STATE": str(td_path / f"state_{real.name}_{active}.txt"),
                    "EMLE_CAPTURE_DIR": str(td_path / f"cap_{real.name}_{active}"),
                    "EMLE_CAPTURE_STRIDE": "1", "EMLE_CAPTURE_SKIP_FIRST": "0",
                    "EMLE_QM_EREF_FILE": str(ref_file), "ENERGY_FILE": str(energy_file),
                })
                env.pop("EMLE_STRICT_ENGRAD", None)
                env.pop("EMLE_QM_MAX_DROP_KCAL", None)
                env.update(extra or {})
                return subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "d_orca_capture.py"), "orc_job.inp"],
                    cwd=workdir, env=env, capture_output=True, text=True,
                )

            # First good call (min/eq path, not capturing) succeeds and writes the window reference
            self.assertEqual(run(good).returncode, 0)
            self.assertAlmostEqual(float(ref_file.read_text()), -270.4)
            engrad = workdir / "orc_job.engrad"
            pcgrad = workdir / "orc_job.pcgrad"
            self.assertTrue(engrad.is_file() and pcgrad.is_file())

            # Silent failure with stale outputs present: non-capture AND capture paths exit 1 and delete them
            for active in ("0", "1"):
                self.assertEqual(run(good).returncode, 0)
                res = run(silent, active=active)
                self.assertEqual(res.returncode, 1, msg=res.stderr)
                self.assertIn("orc_job.engrad", res.stderr)
                self.assertFalse(engrad.exists())
                self.assertFalse(pcgrad.exists())
            self.assertEqual(list((td_path / "cap_silent_orca_1").iterdir()), [])

            # Point charges referenced but no pcgrad written -> fail
            res_pc = run(no_pc)
            self.assertEqual(res_pc.returncode, 1)
            self.assertIn("orc_job.pcgrad", res_pc.stderr)

            # Old behaviour on request: execv passthrough, stale engrad left alone
            engrad.write_text("# The current total energy in Eh\n#\n -270.4\n", encoding="utf-8")
            self.assertEqual(run(silent, extra={"EMLE_STRICT_ENGRAD": "0"}).returncode, 0)
            self.assertTrue(engrad.is_file())

            # Ordinary fluctuation (-20 kcal/mol) passes; an r0-w18-like hole (-0.62 Eh = -389 kcal/mol)
            # fails on both paths and leaves no forces behind
            energy_file.write_text("-270.4319\n", encoding="utf-8")
            self.assertEqual(run(good).returncode, 0)
            self.assertEqual(run(good, active="1").returncode, 0)
            energy_file.write_text("-271.022267\n", encoding="utf-8")
            for active in ("0", "1"):
                res_hole = run(good, active=active)
                self.assertEqual(res_hole.returncode, 1)
                self.assertIn("below the window reference", res_hole.stderr)
                self.assertFalse(engrad.exists())
            self.assertEqual(run(good, extra={"EMLE_QM_MAX_DROP_KCAL": "0"}).returncode, 0)
            self.assertEqual(run(good, extra={"EMLE_QM_MAX_DROP_KCAL": "500"}).returncode, 0)

    def test_atomic_capture_rejects_failed_client_and_missing_engrad(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            workdir = td_path / "work"
            workdir.mkdir()
            (workdir / "orc_job.inp").write_text("! EnGrad\n*xyzfile 0 1 inpfile.xyz\n", encoding="utf-8")
            (workdir / "inpfile.xyz").write_text("2\n\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", encoding="utf-8")

            # Failing client (non-zero exit): must NOT leave step_000000 or .tmp behind
            fail_orca = td_path / "fail_orca"
            fail_orca.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(3)\n", encoding="utf-8")
            fail_orca.chmod(fail_orca.stat().st_mode | stat.S_IXUSR)

            cap_fail = td_path / "cap_fail"
            env = os.environ.copy()
            env.update({
                "EMLE_REAL_ORCA": str(fail_orca),
                "EMLE_CAPTURE_ACTIVE": "1",
                "EMLE_CAPTURE_STATE": str(td_path / "st_fail.txt"),
                "EMLE_CAPTURE_DIR": str(cap_fail),
                "EMLE_CAPTURE_STRIDE": "1",
                "EMLE_CAPTURE_SKIP_FIRST": "0",
            })
            res = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "d_orca_capture.py"), "orc_job.inp"],
                cwd=workdir, env=env,
            )
            self.assertEqual(res.returncode, 3)
            self.assertEqual(list(cap_fail.iterdir()), [])

            # Client exits 0 but writes NaN engrad: must abort and leave NO step dir behind
            nan_orca = td_path / "nan_orca"
            nan_orca.write_text(
                "#!/usr/bin/env python3\n"
                "from pathlib import Path\n"
                "Path('orc_job.engrad').write_text('# The current total energy in Eh\\n#\\n nan\\n')\n",
                encoding="utf-8",
            )
            nan_orca.chmod(nan_orca.stat().st_mode | stat.S_IXUSR)
            cap_nan = td_path / "cap_nan"
            env.update({
                "EMLE_REAL_ORCA": str(nan_orca),
                "EMLE_CAPTURE_STATE": str(td_path / "st_nan.txt"),
                "EMLE_CAPTURE_DIR": str(cap_nan),
            })
            res2 = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "d_orca_capture.py"), "orc_job.inp"],
                cwd=workdir, env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(res2.returncode, 0)
            self.assertEqual(list(cap_nan.iterdir()), [])


class TestStageDExtractAndStageERoundTrip(unittest.TestCase):
    def test_autocorrelation_estimator(self):
        rng = np.random.default_rng(123)
        white = rng.normal(0.0, 1.0, size=2000)
        tau_w = d_extract.integrated_autocorrelation_samples(white)
        self.assertGreaterEqual(tau_w, 0.5)
        self.assertLess(tau_w, 1.2)

        # Strongly correlated AR(1) with phi = 0.9 -> analytic tau_int = 0.5*(1+0.9)/(1-0.9) = 9.5
        phi = 0.9
        ar = np.zeros(4000)
        eps = rng.normal(0.0, 1.0, size=4000)
        for i in range(1, len(ar)):
            ar[i] = phi * ar[i - 1] + eps[i]
        tau_ar = d_extract.integrated_autocorrelation_samples(ar)
        self.assertGreater(tau_ar, 5.0)
        self.assertLess(tau_ar, 16.0)

    def _build_synthetic_run(self, root: Path, phase: str, run_id: str, windows,
                             tilted_left: bool = False, sparse_window=None, n_part: int = 400,
                             sum_wall: bool = True, sum_wall_margin: float = 5.6,
                             rc_json_path: Path = REAL_RC_JSON, mean_shift_fn=None):
        syms, base_pos = _load_reactant_geom()
        rc_info = d_prepare.load_and_validate_rc_json(rc_json_path)
        centers = d_prepare.phase_centers_array(rc_info, phase, extended=True)

        # Create real dummy model files so run_manifest.json and partNN_done.json record exact SHA-256 hashes
        model_dir = root.parent / f"models_{run_id}_{phase}"
        model_dir.mkdir(parents=True, exist_ok=True)
        mace_file = model_dir / "stage_c_model.pt"
        mace_file.write_bytes(b"synthetic-mace-model-v1\n")
        emle_file = model_dir / "emle_params.mat"
        emle_file.write_bytes(b"synthetic-emle-params-v1\n")

        prep_argv = [
            "--rc-json", str(rc_json_path),
            "--outdir", str(root),
            "--phase", phase,
            "--windows", ",".join(str(w) for w in windows),
            "--run-id", run_id,
            "--mace-model", str(mace_file),
            "--mace-commit", "abc123def",
            "--emle-model", str(emle_file),
            "--prod-steps", str(n_part),
            "--dumpave-stride", "1",
            "--capture-stride", "10",
            "--qmcut", "9.0",
        ]
        if sum_wall:
            prep_argv += ["--sum-wall-margin", str(sum_wall_margin)]
        else:
            prep_argv.append("--no-sum-wall")

        manifest = d_prepare.prepare(d_prepare.parse_args(prep_argv))
        rc_sha = manifest["rc_json_sha256"]
        mace_sha = manifest["mace_model_sha256"]
        emle_sha = manifest["emle_model_sha256"]
        backend = "mace" if phase == "water" else "d_orca_capture.mace_vacuum_backend"

        rng = np.random.default_rng(77)
        for w in windows:
            wdir = root / phase / f"w{w:02d}"
            rc0 = float(centers[w])
            disang_sha = d_prepare.sha256_file(wdir / "disang.rst")
            # Bias shift if testing reactant-minimum edge warning or custom potential
            if mean_shift_fn is not None:
                mean_shift = float(mean_shift_fn(w, rc0))
            else:
                mean_shift = -0.05 if (tilted_left and rc0 < -0.5) else 0.0
            # Generate 2 parts x n_part steps with mild correlation (phi=0.6)
            series = np.zeros(2 * n_part)
            series[0] = rng.normal(0.0, 0.04)
            for i in range(1, len(series)):
                series[i] = 0.6 * series[i - 1] + rng.normal(0.0, 0.032)
            rc_vals = rc0 + mean_shift + series
            s_vals = np.array([sum(_bonds_for_rc(float(v))) for v in rc_vals], dtype=float)

            # Equilibration & Part 1 boundary restarts
            _write_ascii_rst7(wdir / "eq.rst7", _geom_with_rc(base_pos, float(rc_vals[0])), title="eq")
            # Part 1 (with duplicate step-0 row to test irest=0 dedup)
            if sum_wall:
                p1_lines = [f"{0:8d} {rc_vals[0]:10.3f} {s_vals[0]:10.3f}"] + [
                    f"{st:8d} {rc_vals[st]:10.3f} {s_vals[st]:10.3f}" for st in range(n_part)
                ]
            else:
                p1_lines = [f"{0:8d} {rc_vals[0]:10.3f}"] + [
                    f"{st:8d} {rc_vals[st]:10.3f}" for st in range(n_part)
                ]
            (wdir / "rc_prod_part01.dat").write_text("\n".join(p1_lines) + "\n", encoding="utf-8")
            _write_ascii_rst7(wdir / "prod_part01.rst7", _geom_with_rc(base_pos, float(rc_vals[n_part - 1])), title="part01")
            (wdir / "part01_done.json").write_text(
                json.dumps({
                    "part": 1,
                    "status": "completed",
                    "start_step": 0,
                    "step_offset": 0,
                    "expected_nsteps": n_part,
                    "nstlim": n_part,
                    "final_nstep": n_part,
                    "end_step": n_part,
                    "dt_ps": 0.001,
                    "start_time_ps": 0.0,
                    "end_time_ps": round(n_part * 0.001, 9),
                    "ig": 2026 + 10000 * 1 + w,
                    "rc_json_sha256": rc_sha,
                    "mace_model_sha256": mace_sha,
                    "emle_model_sha256": emle_sha,
                    "disang_sha256": disang_sha,
                    "backend": backend,
                    "method": "electrostatic",
                }, indent=2) + "\n",
                encoding="utf-8",
            )

            # Part 2 (restart, no duplicate step-0 row)
            if sum_wall:
                p2_lines = [
                    f"{st:8d} {rc_vals[n_part + st]:10.3f} {s_vals[n_part + st]:10.3f}" for st in range(n_part)
                ]
            else:
                p2_lines = [
                    f"{st:8d} {rc_vals[n_part + st]:10.3f}" for st in range(n_part)
                ]
            (wdir / "rc_prod_part02.dat").write_text("\n".join(p2_lines) + "\n", encoding="utf-8")
            _write_ascii_rst7(wdir / "prod_part02.rst7", _geom_with_rc(base_pos, float(rc_vals[-1])), title="part02")
            (wdir / "part02_done.json").write_text(
                json.dumps({
                    "part": 2,
                    "status": "completed",
                    "start_step": n_part,
                    "step_offset": n_part,
                    "expected_nsteps": n_part,
                    "nstlim": n_part,
                    "final_nstep": n_part,
                    "end_step": 2 * n_part,
                    "dt_ps": 0.001,
                    "start_time_ps": round(n_part * 0.001, 9),
                    "end_time_ps": round(2 * n_part * 0.001, 9),
                    "ig": 2026 + 10000 * 2 + w,
                    "rc_json_sha256": rc_sha,
                    "mace_model_sha256": mace_sha,
                    "emle_model_sha256": emle_sha,
                    "disang_sha256": disang_sha,
                    "backend": backend,
                    "method": "electrostatic",
                }, indent=2) + "\n",
                encoding="utf-8",
            )

            # Write captured snapshots every 10 steps (or only 3 for sparse_window)
            snap_steps = [200, 400, 600] if (sparse_window is not None and w == sparse_window) else list(range(0, 2 * n_part, 10))
            for gstep in snap_steps:
                part = 1 if gstep < n_part else 2
                lstep = gstep if part == 1 else gstep - n_part
                sdir = wdir / "snapshots" / f"part{part:02d}" / f"step_{gstep:06d}"
                pos = _geom_with_rc(base_pos, float(rc_vals[gstep]))
                _write_snapshot(
                    sdir, syms, pos, part=part, md_step=gstep, local_step=lstep,
                    dt_ps=0.001, phase=phase,
                )
        return manifest

    def test_extract_sparse_active_and_stage_e_roundtrip(self):
        for phase in ("gas", "water"):
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                run_dir = td_path / f"run_{phase}"
                windows = [4, 10, 20]
                self._build_synthetic_run(run_dir, phase, "d1_test", windows, sparse_window=10)

                out_rand = td_path / f"ext_{phase}_rand"
                manifest = d_extract.extract(d_extract.parse_args([
                    str(run_dir),
                    "--phase", phase,
                    "--outdir", str(out_rand),
                    "--ensemble", "production",
                    "--selection", "random",
                    "--equil-ps", "0.1",
                    "--n-per-window", "10",
                    "--seed", "2026",
                    "--allow-missing-windows",
                ]))
                self.assertTrue(manifest["hamiltonian_provenance"]["verified"])
                self.assertEqual(manifest["hamiltonian_provenance"]["n_parts_checked"], 6)
                self.assertTrue(manifest["integrity_gate_passed"])
                self.assertFalse(manifest["integrity_gate_bypassed"])
                self.assertEqual(manifest["ensemble_status"], "production")
                self.assertEqual(manifest["dissociated_windows"], [])
                self.assertAlmostEqual(manifest["max_min_bond_A"], 3.0)
                self.assertAlmostEqual(manifest["warn_min_bond_A"], 2.5)
                self.assertEqual(len(manifest["missing_windows"]), 43)
                # Verify sparse window w10 kept <= 3 without padding
                pw = {r["window_id"]: r for r in manifest["per_window"]}
                self.assertEqual(pw[10]["n_kept"], 3)
                self.assertEqual(pw[10]["n_available"], 3)
                self.assertEqual(pw[4]["n_kept"], 10)
                self.assertEqual(pw[20]["n_kept"], 10)
                self.assertTrue(any("without padding" in w for w in manifest["warnings"]))

                # Verify decorrelation spacing >= stride_steps on kept frames
                for w in windows:
                    w_steps = sorted(f["step"] for f in manifest["frames"] if f["window_id"] == w)
                    for a, b in zip(w_steps, w_steps[1:]):
                        self.assertGreaterEqual(b - a, pw[w]["stride_steps"])

                # Verify ML .npz files load cleanly in pmf.py
                for name in (f"{phase}_ml_full.npz", f"{phase}_ml_decorr.npz"):
                    d = pmf.load_npz(str(out_rand / name))
                    self.assertEqual(pmf.resolve_temperature(None, d), 300.0)
                    self.assertEqual(len(d["centers"]), 46)
                    self.assertEqual(len(d["kappas"]), 46)
                d_full = pmf.load_npz(str(out_rand / f"{phase}_ml_full.npz"))
                d_dec = pmf.load_npz(str(out_rand / f"{phase}_ml_decorr.npz"))
                self.assertLess(len(d_dec["rc"]), len(d_full["rc"]))

                # Verify active-learning mode writes strictly separate files
                out_act = td_path / f"ext_{phase}_active"
                act_manifest = d_extract.extract(d_extract.parse_args([
                    str(run_dir),
                    "--phase", phase,
                    "--outdir", str(out_act),
                    "--ensemble", "production",
                    "--selection", "active",
                    "--equil-ps", "0.1",
                    "--n-per-window", "5",
                    "--allow-missing-windows",
                ]))
                self.assertEqual(act_manifest["selection"], "active")
                self.assertTrue((out_act / "active_frames.extxyz").is_file())
                self.assertTrue((out_act / "active_manifest.json").is_file())
                self.assertFalse((out_act / "frames.extxyz").exists())
                self.assertFalse((out_act / "extraction_manifest.json").exists())
                if phase == "water":
                    self.assertTrue((out_act / "active_frames_pc.npz").is_file())
                    self.assertFalse((out_act / "frames_pc.npz").exists())

                # Verify B2 input generation works on extracted frames
                extxyz = out_rand / "frames.extxyz"
                pc_file = out_rand / "frames_pc.npz"
                frames = b2_io.read_extxyz(str(extxyz))
                for fr in frames:
                    self.assertIn("d_break_A", fr["info"])
                    self.assertIn("d_form_A", fr["info"])
                    self.assertIn("min_reactive_bond_A", fr["info"])
                    self.assertLessEqual(float(fr["info"]["min_reactive_bond_A"]), 3.0)
                pcs = b2_io.load_pc(str(pc_file)) if phase == "water" else {}
                b2_out = td_path / f"b2_{phase}"
                b2_out.mkdir()
                b2_m = b2_make_inputs.build(frames, pcs, str(b2_out), "r2SCAN-3c TightSCF EnGrad")
                self.assertEqual(len(b2_m["frames"]), len(frames))

                # Full round-trip with make_stage_e_input.py (--ensemble production --run-id d1_test --selection random)
                labelled = []
                mace_rows = []
                emle_rows = []
                meta_by_id = {r["frame_id"]: r for r in manifest["frames"]}
                for fr in frames:
                    fid = fr["info"]["frame_id"]
                    rc_v = float(fr["info"]["rc"])
                    e_vac = -7358.95 + 0.01 * rc_v
                    e_int = -0.35 if phase == "water" else 0.0
                    info = dict(fr["info"])
                    info["level"] = b2_io.LEVEL
                    info["energy_vac"] = e_vac
                    if phase == "water":
                        info["energy_emb"] = e_vac + e_int
                        info["e_int"] = e_int
                    labelled.append({"symbols": fr["symbols"], "pos": fr["pos"], "arrays": {}, "info": info})
                    sha = meta_by_id[fid]["snapshot_sha256"]
                    mace_rows.append({
                        "frame_id": fid,
                        "predicted_energy_eV": e_vac + 0.002,
                        "reference_energy_eV": e_vac,
                        "rc_A": rc_v,
                        "snapshot_sha256": sha,
                    })
                    if phase == "water":
                        emle_rows.append({
                            "frame_id": fid,
                            "predicted_eV": e_int + 0.01,
                            "reference_eV": e_int,
                            "n_mm_sites": meta_by_id[fid]["n_mm_sites"],
                            "rc_A": rc_v,
                            "snapshot_sha256": sha,
                        })

                lab_path = td_path / f"labelled_{phase}.extxyz"
                b2_io.write_extxyz(str(lab_path), labelled)
                mace_csv = td_path / f"mace_{phase}.csv"
                with mace_csv.open("w", newline="", encoding="utf-8") as fh:
                    wtr = csv.DictWriter(fh, fieldnames=list(mace_rows[0]))
                    wtr.writeheader()
                    wtr.writerows(mace_rows)

                stage_e_npz = td_path / f"stage_e_{phase}.npz"
                cmd = [
                    str(lab_path),
                    "--mace-csv", str(mace_csv),
                    "--out", str(stage_e_npz),
                    "--rc-json", str(REAL_RC_JSON),
                    "--ensemble", "production",
                    "--run-id", "d1_test",
                    "--selection", "random",
                    "--mace-model-sha256", manifest["mace_model_sha256"],
                    "--extraction-manifest", str(out_rand / "extraction_manifest.json"),
                ]
                if phase == "water":
                    emle_json = td_path / "emle_water.json"
                    emle_json.write_text(json.dumps({"frames": emle_rows}), encoding="utf-8")
                    cmd += ["--emle-json", str(emle_json), "--pc", str(pc_file)]

                rc_code = make_stage_e_input.main(cmd)
                self.assertEqual(rc_code, 0)
                out_npz = np.load(stage_e_npz, allow_pickle=False)
                self.assertEqual(str(out_npz["ensemble"]), "production")
                self.assertEqual(str(out_npz["selection"]), "random")
                self.assertEqual(str(out_npz["run_id"]), "d1_test")
                self.assertEqual(str(out_npz["snapshot_check"]), f"passed ({len(frames)}/{len(frames)})")
                if phase == "water":
                    self.assertEqual(str(out_npz["pc_check"]), "passed")

                # Hygiene check on extraction manifest
                user = getpass.getuser()
                m_txt = (out_rand / "extraction_manifest.json").read_text(encoding="utf-8")
                self.assertNotIn("/" + "home/", m_txt)
                self.assertNotIn("/" + "Users/", m_txt)
                if len(user) >= 3:
                    self.assertNotIn(user, m_txt)

    def test_wham_check_and_reactant_edge_warning(self):
        centers, k_harm, temp = make_stage_e_input.read_rc_json(str(REAL_RC_JSON))
        rng = np.random.default_rng(99)
        kT = pmf.KB * temp
        # Potential F(x) strictly decreasing toward the left edge so reactant min sits on left edge
        rc_list, win_list = [], []
        for w, c in enumerate(centers):
            # Sample biased harmonic distribution under linear slope F(x) = +15 * (x + 2.5)
            # Effective center shifts left by -15 / k_harm = -0.15 A
            mu = c - 15.0 / k_harm
            sigma = math.sqrt(kT / k_harm)
            rc_list.append(rng.normal(mu, sigma, size=120))
            win_list.append(np.full(120, w, dtype=int))
        rc_all = np.concatenate(rc_list)
        win_all = np.concatenate(win_list)

        res = d_extract.run_wham_check(rc_all, win_all, centers, k_harm, temp, nbins=80)
        self.assertEqual(res["status"], "ok")
        self.assertIsNotNone(res["reactant_edge_warning"])
        self.assertIn("left edge", res["reactant_edge_warning"].lower())

    def test_rc_mismatch_and_b1_production_guards(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_guard"
            self._build_synthetic_run(run_dir, "gas", "d1_guard", [4])

            # Reject production ensemble with b1-prefixed run_id
            with self.assertRaises(ValueError):
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_b1"),
                    "--run-id", "b1_seed", "--ensemble", "production", "--allow-missing-windows",
                ]))

            # Perturb one captured snapshot's inpfile.xyz so RC mismatches DUMPAVE by > 0.002 A
            # Even with --n-per-window 1, pre-selection validation catches the mismatch immediately
            syms, base_pos = _load_reactant_geom()
            sdir = run_dir / "gas" / "w04" / "snapshots" / "part01" / "step_000200"
            bad_pos = _geom_with_rc(base_pos, 0.5)
            _write_snapshot(sdir, syms, bad_pos, part=1, md_step=200, local_step=200, dt_ps=0.001, phase="gas")
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_badrc"),
                    "--ensemble", "production", "--n-per-window", "1", "--allow-missing-windows",
                ]))
            self.assertIn("RC mismatch", str(ctx.exception))

    def test_interrupted_part_rejection_in_extract(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_interrupted"
            self._build_synthetic_run(run_dir, "gas", "d1_inter", [4, 5], n_part=400)

            # Case 1: 1,000 / 20,000-step interrupted part03 (partial rst7 + DUMPAVE without part03_done.json)
            w4 = run_dir / "gas" / "w04"
            (w4 / "prod_part03.rst7").write_text("partial\n1\n0 0 0\n", encoding="utf-8")
            p3_lines = [f"{st:8d} {-2.100:10.3f} {4.960:10.3f}" for st in range(0, 1000, 10)]
            (w4 / "rc_prod_part03.dat").write_text("\n".join(p3_lines) + "\n", encoding="utf-8")

            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_prod_inter"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("part03", str(ctx.exception))

            # Diagnostic mode skips interrupted part03 cleanly and records it in incomplete_parts
            diag = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_diag_inter"),
                "--ensemble", "diagnostic",
            ]))
            self.assertIn("w04", diag["incomplete_parts"])
            self.assertEqual(diag["incomplete_parts"]["w04"][0]["part"], 3)

            # Case 2: Forged part03_done.json claiming 20,000 steps while DUMPAVE stops at step 990
            done1 = json.loads((w4 / "part01_done.json").read_text(encoding="utf-8"))
            (w4 / "part03_done.json").write_text(
                json.dumps({
                    **done1,
                    "part": 3,
                    "start_step": 800,
                    "expected_nsteps": 20000,
                    "final_nstep": 20000,
                    "end_step": 20800,
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx2:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_short_dump"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("short of", str(ctx2.exception))

            # Clean up part03 and break step chain on part02 -> must raise ValueError in production
            for name in ("prod_part03.rst7", "rc_prod_part03.dat", "part03_done.json"):
                (w4 / name).unlink()
            done2 = json.loads((w4 / "part02_done.json").read_text(encoding="utf-8"))
            done2["start_step"] = 450
            done2["end_step"] = 850
            (w4 / "part02_done.json").write_text(json.dumps(done2), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx3:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_chain"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("non-contiguous step chain", str(ctx3.exception))

    def test_incomplete_and_unmatched_captures_excluded_before_selection(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_caps"
            self._build_synthetic_run(run_dir, "water", "d1_caps", [4], n_part=400)

            w4 = run_dir / "water" / "w04"
            syms, base_pos = _load_reactant_geom()

            # 1. Input-only capture directory (no meta.json, no orc_job.engrad)
            input_only = w4 / "snapshots" / "part01" / "step_000105"
            input_only.mkdir(parents=True)
            (input_only / "orc_job.inp").write_text("! EnGrad\n*xyzfile 0 1 inpfile.xyz\n", encoding="utf-8")
            (input_only / "inpfile.xyz").write_text("2\n\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")

            # 2. Failed-status capture directory
            failed_dir = w4 / "snapshots" / "part01" / "step_000115"
            _write_snapshot(
                failed_dir, syms, _geom_with_rc(base_pos, -2.1),
                part=1, md_step=115, local_step=115, dt_ps=0.001, phase="water", status="failed",
            )

            # 3. Orphaned atomic staging .tmp directory
            tmp_dir = w4 / "snapshots" / "part01" / "step_000125.tmp"
            tmp_dir.mkdir(parents=True)
            (tmp_dir / "orc_job.inp").write_text("! EnGrad\n", encoding="utf-8")

            # 4. Unmatched-step capture (valid status='ok' + engrad, but local_step=9999 not in DUMPAVE)
            unmatched_dir = w4 / "snapshots" / "part02" / "step_009999"
            _write_snapshot(
                unmatched_dir, syms, _geom_with_rc(base_pos, -2.1),
                part=2, md_step=9999, local_step=9599, dt_ps=0.001, phase="water", status="ok",
            )

            out_dir = td_path / "ext_caps"
            manifest = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "water", "--outdir", str(out_dir),
                "--ensemble", "production", "--n-per-window", "200", "--allow-missing-windows",
            ]))
            exported_steps = {f["step"] for f in manifest["frames"]}
            for bad_step in (105, 115, 125, 9999):
                self.assertNotIn(bad_step, exported_steps)
            self.assertTrue(all(f["dumpave_matched"] for f in manifest["frames"]))

            # Verify extxyz frames never include any of those bad steps with selected=1
            disk_frames = b2_io.read_extxyz(str(out_dir / "frames.extxyz"))
            disk_steps = {int(fr["info"]["step"]) for fr in disk_frames}
            for bad_step in (105, 115, 125, 9999):
                self.assertNotIn(bad_step, disk_steps)

            self.assertIn("w04", manifest["incomplete_captures"])
            self.assertGreaterEqual(len(manifest["incomplete_captures"]["w04"]), 3)
            self.assertIn(9999, manifest["per_window"][0]["unmatched_snapshot_steps"])

    def test_hamiltonian_and_rc_json_provenance_guards(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_prov"
            self._build_synthetic_run(run_dir, "water", "d1_prov", [4], n_part=400)

            # 1. Mismatched --rc-json override must be refused in production
            alt_rc = td_path / "alt_rc.json"
            rc_data = json.loads(REAL_RC_JSON.read_text(encoding="utf-8"))
            rc_data["description"] = "modified copy with different sha256"
            alt_rc.write_text(json.dumps(rc_data, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_rc:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "water", "--outdir", str(td_path / "out_bad_rc"),
                    "--rc-json", str(alt_rc), "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("rc.json SHA-256 mismatch", str(ctx_rc.exception))

            # 2. Per-part MACE model mismatch (part01 model A vs part02 model B) -> refused in production
            p2_path = run_dir / "water" / "w04" / "part02_done.json"
            orig_p2 = json.loads(p2_path.read_text(encoding="utf-8"))
            bad_mace_p2 = dict(orig_p2, mace_model_sha256="f" * 64)
            p2_path.write_text(json.dumps(bad_mace_p2), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_mace:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "water", "--outdir", str(td_path / "out_bad_mace"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("mace_model_sha256", str(ctx_mace.exception))

            # 3. Per-part EMLE model mismatch -> refused in production
            bad_emle_p2 = dict(orig_p2, emle_model_sha256="e" * 64)
            p2_path.write_text(json.dumps(bad_emle_p2), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_emle:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "water", "--outdir", str(td_path / "out_bad_emle"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("emle_model_sha256", str(ctx_emle.exception))

            # 4. Per-part prmtop_sha256 mismatch -> refused in production
            p1_path = run_dir / "water" / "w04" / "part01_done.json"
            orig_p1 = json.loads(p1_path.read_text(encoding="utf-8"))
            p1_path.write_text(json.dumps(dict(orig_p1, prmtop_sha256="1" * 64)), encoding="utf-8")
            p2_path.write_text(json.dumps(dict(orig_p2, prmtop_sha256="9" * 64)), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_top:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "water", "--outdir", str(td_path / "out_bad_prmtop"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("prmtop_sha256", str(ctx_top.exception))

            # 5. Per-window disang_sha256 mismatch across parts -> refused in production
            p2_path.write_text(json.dumps(dict(orig_p2, prmtop_sha256="1" * 64, disang_sha256="8" * 64)), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_dis:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "water", "--outdir", str(td_path / "out_bad_disang"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("disang_sha256", str(ctx_dis.exception))

    def test_missing_and_empty_windows_guard(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_cov"
            self._build_synthetic_run(run_dir, "gas", "d1_cov", [4, 10], n_part=400)

            # Missing windows refused in production unless --allow-missing-windows is passed
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_fail"),
                    "--ensemble", "production",
                ]))
            self.assertIn("missing window", str(ctx.exception).lower())
            self.assertIn("--allow-missing-windows", str(ctx.exception))

            # Succeeds when --allow-missing-windows is passed, recording missing_windows
            m_ok = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_ok"),
                "--ensemble", "production", "--allow-missing-windows",
            ]))
            self.assertEqual(len(m_ok["missing_windows"]), 44)
            self.assertEqual(m_ok["empty_windows"], [])

            # Diagnostic mode warns and continues without --allow-missing-windows
            m_diag = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_diag"),
                "--ensemble", "diagnostic",
            ]))
            self.assertEqual(len(m_diag["missing_windows"]), 44)

            # Empty post-equilibration windows (e.g. equil-ps exceeds trajectory length) refused
            with self.assertRaises(ValueError) as ctx_empty:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_empty"),
                    "--ensemble", "production", "--equil-ps", "10.0",
                ]))
            self.assertIn("empty", str(ctx_empty.exception).lower())

    def test_run_window_sh_orca_verification_and_interrupted_resume(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            model_a = td_path / "model_a.pt"
            model_a.write_bytes(b"mace-model-A-content\n")
            model_b = td_path / "model_b.pt"
            model_b.write_bytes(b"mace-model-B-content\n")
            emle_mat = td_path / "emle_custom.mat"
            emle_mat.write_bytes(b"emle-mat-content\n")

            run_dir = td_path / "run_shell"
            manifest = d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(run_dir),
                "--phase", "gas",
                "--windows", "4",
                "--run-id", "d1_shell",
                "--mace-model", str(model_a),
                "--emle-model", str(emle_mat),
                "--min-steps", "0",
                "--eq-steps", "20",
                "--prod-steps", "30",
                "--dumpave-stride", "10",
                "--capture-stride", "10",
            ]))
            w4 = run_dir / "gas" / "w04"
            runner = run_dir / "run_window.sh"

            # Create mock bin directory with mock emle-server, mock sander, and mock emle orca client
            bin_dir = td_path / "mock_bin"
            bin_dir.mkdir()

            mock_srv = bin_dir / "emle-server"
            mock_srv.write_text(
                "#!/usr/bin/env python3\n"
                "import os, pathlib, signal, time\n"
                "pathlib.Path('emle_port.txt').write_text(os.environ.get('EMLE_PORT', '12345') + '\\n')\n"
                "print('Waiting for a connection', flush=True)\n"
                "if os.environ.get('MOCK_SERVER_FAIL') == '1':\n"
                "    print('Failed!', flush=True)\n"
                "signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit(0)))\n"
                "while True:\n"
                "    time.sleep(0.1)\n",
                encoding="utf-8",
            )
            mock_srv.chmod(mock_srv.stat().st_mode | stat.S_IXUSR)

            # Non-EMLE fake orca (simulates a cluster real-ORCA binary on PATH)
            fake_real_orca = td_path / "cluster_orca_bin"
            fake_real_orca.write_text("#!/usr/bin/env bash\necho REAL ORCA\n", encoding="utf-8")
            fake_real_orca.chmod(fake_real_orca.stat().st_mode | stat.S_IXUSR)

            mock_sander = bin_dir / "sander"
            mock_sander.write_text(
                "#!/usr/bin/env python3\n"
                "import os, pathlib, re, sys\n"
                "args = sys.argv[1:]\n"
                "def arg_val(flag):\n"
                "    return args[args.index(flag) + 1]\n"
                "in_f, out_f, c_f, r_f = arg_val('-i'), arg_val('-o'), arg_val('-c'), arg_val('-r')\n"
                "txt = pathlib.Path(in_f).read_text(encoding='utf-8')\n"
                "m = re.search(r'nstlim\\s*=\\s*(\\d+)', txt)\n"
                "nstlim = int(m.group(1)) if m else 10\n"
                "m_d = re.search(r'DUMPAVE\\s*=\\s*(\\S+)', txt)\n"
                "dump_f = m_d.group(1) if m_d else None\n"
                "pathlib.Path('sander_calls.log').open('a', encoding='utf-8').write(f'{in_f}|{c_f}|{r_f}\\n')\n"
                "if os.environ.get('MOCK_TRUNCATE_PART') == '1' and in_f.startswith('prod_part'):\n"
                "    pathlib.Path(out_f).write_text(' NSTEP =       10   TIME(PS) =       0.010\\n')\n"
                "    pathlib.Path(r_f).write_text('trunc\\n1\\n0.0 0.0 0.0\\n')\n"
                "    sys.exit(0)\n"
                "hot = os.environ.get('MOCK_HOT_TEMP', '')\n"
                "pathlib.Path(out_f).write_text(\n"
                "    f' NSTEP = {nstlim:8d}   TIME(PS) = {nstlim * 0.001:10.3f}  TEMP(K) = {hot or \"300.00\"}\\n'\n"
                "    '|  Total wall time:        0.05 seconds\\n'\n"
                ")\n"
                "pathlib.Path(r_f).write_text('rst\\n1\\n0.0 0.0 0.0\\n0.0 0.0 0.0\\n')\n"
                "if dump_f:\n"
                "    pathlib.Path(dump_f).write_text('\\n'.join(f'{s:8d} -2.100' for s in range(0, nstlim, 10)) + '\\n')\n",
                encoding="utf-8",
            )
            mock_sander.chmod(mock_sander.stat().st_mode | stat.S_IXUSR)

            # 1. Refuse when emle-server's dir has NO orca even if another 'orca' is on PATH
            other_bin = td_path / "other_bin"
            other_bin.mkdir()
            (other_bin / "orca").write_text("#!/usr/bin/env bash\necho WRONG ORCA\n", encoding="utf-8")
            (other_bin / "orca").chmod(0o755)
            env_no_orca = os.environ.copy()
            env_no_orca["PATH"] = f"{other_bin}:{env_no_orca['PATH']}"
            res_missing = subprocess.run(
                [str(runner), "gas", "w04", "--sander", str(mock_sander), "--emle-server", str(mock_srv)],
                env=env_no_orca, capture_output=True, text=True,
            )
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertIn("refusing unsafe fallback", res_missing.stderr)

            # 2. Refuse explicit --real-orca pointing to non-EMLE orca binary
            res_bad_orca = subprocess.run(
                [
                    str(runner), "gas", "w04",
                    "--sander", str(mock_sander),
                    "--emle-server", str(mock_srv),
                    "--real-orca", str(fake_real_orca),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res_bad_orca.returncode, 0)
            self.assertIn("emle._socket", res_bad_orca.stderr)

            # Now place valid mock EMLE socket client next to emle-server
            emle_orca = bin_dir / "orca"
            emle_orca.write_text(
                "#!/usr/bin/env python3\n"
                "# EMLE client (from emle._socket import main)\n"
                "import sys\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            emle_orca.chmod(emle_orca.stat().st_mode | stat.S_IXUSR)

            # 3. Plant interrupted eq.rst7 (NO eq_done.json) AND interrupted part01 artifacts (NO part01_done.json)
            (w4 / "eq.rst7").write_text("stale_eq\n1\n0 0 0\n", encoding="utf-8")
            (w4 / "prod_part01.rst7").write_text("stale_p1\n1\n0 0 0\n", encoding="utf-8")
            (w4 / "rc_prod_part01.dat").write_text("0 -9.999\n", encoding="utf-8")
            stale_snap = w4 / "snapshots" / "part01" / "step_000000"
            stale_snap.mkdir(parents=True)
            (stale_snap / "stale.txt").write_text("stale\n", encoding="utf-8")

            res1 = subprocess.run(
                [
                    str(runner), "gas", "w04",
                    "--parts-to-run", "1",
                    "--sander", str(mock_sander),
                    "--emle-server", str(mock_srv),
                    "--prmtop", str(REPO_ROOT / "system" / "gas.prmtop"),
                    "--init-rst7", str(REPO_ROOT / "system" / "gas.rst7"),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(res1.returncode, 0, msg=res1.stderr + res1.stdout)
            # Verify eq was rerun cleanly and eq_done.json written
            eq_done = json.loads((w4 / "eq_done.json").read_text(encoding="utf-8"))
            self.assertEqual(eq_done["status"], "completed")
            self.assertEqual(eq_done["rc_json_sha256"], manifest["rc_json_sha256"])
            self.assertEqual(eq_done["mace_model_sha256"], d_prepare.sha256_file(model_a))
            self.assertEqual(eq_done["emle_model_sha256"], d_prepare.sha256_file(emle_mat))

            # Verify part01 was rerun (NOT advanced to part02) and stale snapshots/part01 was purged
            self.assertFalse((w4 / "part02_done.json").exists())
            self.assertFalse((stale_snap / "stale.txt").exists())
            p1_done = json.loads((w4 / "part01_done.json").read_text(encoding="utf-8"))
            self.assertEqual(p1_done["status"], "completed")
            self.assertEqual(p1_done["part"], 1)
            self.assertEqual(p1_done["start_step"], 0)
            self.assertEqual(p1_done["expected_nsteps"], 30)
            self.assertEqual(p1_done["final_nstep"], 30)
            self.assertEqual(p1_done["end_step"], 30)
            self.assertEqual(p1_done["ig"], 2026 + 10000 * 1 + 4)
            self.assertEqual(p1_done["rc_json_sha256"], manifest["rc_json_sha256"])
            self.assertEqual(p1_done["mace_model_sha256"], d_prepare.sha256_file(model_a))
            self.assertEqual(p1_done["emle_model_sha256"], d_prepare.sha256_file(emle_mat))
            self.assertEqual(p1_done["backend"], "d_orca_capture.mace_vacuum_backend")
            self.assertEqual(p1_done["method"], "electrostatic")

            calls1 = (w4 / "sander_calls.log").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls1), 2)
            self.assertTrue(calls1[0].startswith("eq.in|"))
            self.assertEqual(calls1[1], "prod_part01.in|eq.rst7|prod_part01.rst7")

            # 4. Next slot with --mace-model model_b skips eq, runs part02, records model_b SHA-256
            res2 = subprocess.run(
                [
                    str(runner), "gas", "w04",
                    "--parts-to-run", "1",
                    "--mace-model", str(model_b),
                    "--sander", str(mock_sander),
                    "--emle-server", str(mock_srv),
                    "--prmtop", str(REPO_ROOT / "system" / "gas.prmtop"),
                    "--init-rst7", str(REPO_ROOT / "system" / "gas.rst7"),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(res2.returncode, 0, msg=res2.stderr + res2.stdout)
            calls2 = (w4 / "sander_calls.log").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls2), 3)  # eq was skipped!
            self.assertEqual(calls2[2], "prod_part02.in|prod_part01.rst7|prod_part02.rst7")
            p2_done = json.loads((w4 / "part02_done.json").read_text(encoding="utf-8"))
            self.assertEqual(p2_done["start_step"], 30)
            self.assertEqual(p2_done["end_step"], 60)
            self.assertEqual(p2_done["ig"], 2026 + 10000 * 2 + 4)
            self.assertEqual(p2_done["mace_model_sha256"], d_prepare.sha256_file(model_b))

            # 5. Truncated part03 (missing Total wall time & short NSTEP) must fail and NOT write part03_done.json
            env_trunc = os.environ.copy()
            env_trunc["MOCK_TRUNCATE_PART"] = "1"
            res3 = subprocess.run(
                [
                    str(runner), "gas", "w04",
                    "--parts-to-run", "1",
                    "--sander", str(mock_sander),
                    "--emle-server", str(mock_srv),
                    "--prmtop", str(REPO_ROOT / "system" / "gas.prmtop"),
                    "--init-rst7", str(REPO_ROOT / "system" / "gas.rst7"),
                ],
                env=env_trunc, capture_output=True, text=True,
            )
            self.assertNotEqual(res3.returncode, 0)
            self.assertFalse((w4 / "part03_done.json").exists())

            # 6. #102 guards: done markers record the server check; 'Failed!' in emle_server.log or
            #    a temperature blow-up must fail the part and leave no part03_done.json
            for done_name in ("eq_done.json", "part01_done.json", "part02_done.json"):
                rec = json.loads((w4 / done_name).read_text(encoding="utf-8"))
                self.assertEqual(rec["emle_server_failures"], 0)
                self.assertEqual(rec["qm_max_drop_kcal"], 100.0)
                self.assertEqual(rec["max_temp_K"], 300.0)
            run_args = [
                str(runner), "gas", "w04", "--parts-to-run", "1",
                "--sander", str(mock_sander), "--emle-server", str(mock_srv),
                "--prmtop", str(REPO_ROOT / "system" / "gas.prmtop"),
                "--init-rst7", str(REPO_ROOT / "system" / "gas.rst7"),
            ]
            env_fail = os.environ.copy()
            env_fail["MOCK_SERVER_FAIL"] = "1"
            res_srv = subprocess.run(run_args, env=env_fail, capture_output=True, text=True)
            self.assertNotEqual(res_srv.returncode, 0)
            self.assertIn("logged 1 'Failed!' line(s) during production part03", res_srv.stderr)
            self.assertFalse((w4 / "part03_done.json").exists())
            env_hot = os.environ.copy()
            env_hot["MOCK_HOT_TEMP"] = "53258.00"
            res_hot = subprocess.run(run_args, env=env_hot, capture_output=True, text=True)
            self.assertNotEqual(res_hot.returncode, 0)
            self.assertIn("TEMP(K) reached 53258.0 K > 1000 K", res_hot.stderr)
            self.assertFalse((w4 / "part03_done.json").exists())
            res_hot_ok = subprocess.run(run_args + ["--max-temp", "60000"], env=env_hot, capture_output=True, text=True)
            self.assertEqual(res_hot_ok.returncode, 0, msg=res_hot_ok.stderr)
            self.assertEqual(json.loads((w4 / "part03_done.json").read_text(encoding="utf-8"))["max_temp_K"], 53258.0)

    def test_run_window_sh_amber24_footers_and_netcdf_restarts(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            model_a = td_path / "model_a.pt"
            model_a.write_bytes(b"mace-model-amber24\n")
            emle_mat = td_path / "emle_amber24.mat"
            emle_mat.write_bytes(b"emle-mat-amber24\n")

            run_dir = td_path / "run_a24"
            d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(run_dir),
                "--phase", "gas",
                "--windows", "4",
                "--run-id", "d1_a24",
                "--mace-model", str(model_a),
                "--emle-model", str(emle_mat),
                "--min-steps", "10",
                "--eq-steps", "20",
                "--prod-steps", "30",
                "--dumpave-stride", "10",
                "--capture-stride", "10",
            ]))
            w4 = run_dir / "gas" / "w04"
            runner = run_dir / "run_window.sh"

            bin_dir = td_path / "mock_bin"
            bin_dir.mkdir()
            mock_srv = bin_dir / "emle-server"
            mock_srv.write_text(
                "#!/usr/bin/env python3\n"
                "import os, pathlib, signal, time\n"
                "pathlib.Path('emle_port.txt').write_text(os.environ.get('EMLE_PORT', '12345') + '\\n')\n"
                "print('Waiting for a connection', flush=True)\n"
                "signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit(0)))\n"
                "while True:\n"
                "    time.sleep(0.1)\n",
                encoding="utf-8",
            )
            mock_srv.chmod(0o755)
            emle_orca = bin_dir / "orca"
            emle_orca.write_text(
                "#!/usr/bin/env python3\n# EMLE client (from emle._socket import main)\nimport sys\nsys.exit(0)\n",
                encoding="utf-8",
            )
            emle_orca.chmod(0o755)

            # Mock sander emitting authentic AmberTools 24.8 footers (NO 'Total wall time') and NetCDF CDF\x02 .rst7
            mock_sander = bin_dir / "sander"
            mock_sander.write_text(
                "#!/usr/bin/env python3\n"
                "import os, pathlib, re, sys\n"
                "import numpy as np\n"
                "from scipy.io import netcdf_file\n"
                "args = sys.argv[1:]\n"
                "def arg_val(flag):\n"
                "    return args[args.index(flag) + 1]\n"
                "in_f, out_f, c_f, r_f = arg_val('-i'), arg_val('-o'), arg_val('-c'), arg_val('-r')\n"
                "txt = pathlib.Path(in_f).read_text(encoding='utf-8')\n"
                "is_min = 'imin=1' in txt\n"
                "m = re.search(r'nstlim\\s*=\\s*(\\d+)', txt)\n"
                "nstlim = int(m.group(1)) if m else 10\n"
                "m_d = re.search(r'DUMPAVE\\s*=\\s*(\\S+)', txt)\n"
                "dump_f = m_d.group(1) if m_d else None\n"
                "mode = os.environ.get('MOCK_A24_MODE', 'ok')\n"
                "def write_nc(path, with_vel):\n"
                "    with netcdf_file(path, 'w', version=2) as nc:\n"
                "        nc.createDimension('atom', 2)\n"
                "        nc.createDimension('spatial', 3)\n"
                "        v = nc.createVariable('coordinates', 'd', ('atom', 'spatial'))\n"
                "        v[:] = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])\n"
                "        if with_vel:\n"
                "            vv = nc.createVariable('velocities', 'd', ('atom', 'spatial'))\n"
                "            vv[:] = np.zeros((2, 3))\n"
                "if is_min:\n"
                "    if mode == 'min_no_final':\n"
                "        pathlib.Path(out_f).write_text('   5.  TIMINGS\\n| Run   done at 12:00:00\\n')\n"
                "    elif mode == 'min_bomb':\n"
                "        pathlib.Path(out_f).write_text('FINAL RESULTS\\nSANDER BOMB in subroutine\\n   5.  TIMINGS\\n')\n"
                "    elif mode == 'min_nan':\n"
                "        pathlib.Path(out_f).write_text('FINAL RESULTS\\n   NSTEP ENERGY\\n    10    NaN\\n   5.  TIMINGS\\n')\n"
                "    elif mode in ('min_uphill_cg', 'min_uphill_both'):\n"
                "        hdr = '   NSTEP       ENERGY          RMS            GMAX         NAME    NUMBER\\n'\n"
                "        if in_f == 'min_sd.in':\n"
                "            e_last = '-1.4000E+02' if mode == 'min_uphill_both' else '-2.5100E+02'\n"
                "            body = hdr + '     10      -2.4000E+02     1.0E-01     2.0E-01     C1           1\\n'\n"
                "            body += '                    FINAL RESULTS\\n' + hdr + f'     50      {e_last}     1.0E-01     2.0E-01     C1           1\\n'\n"
                "        else:\n"
                "            body = hdr + '     10      -2.0000E+02     1.0E-01     2.0E-01     C1           1\\n'\n"
                "            body += hdr + '     20      -2.5000E+02     1.0E-01     2.0E-01     C1           1\\n'\n"
                "            body += '                    FINAL RESULTS\\n' + hdr + '     30      -1.5000E+02     9.0E+00     3.9E+02     C4           4\\n'\n"
                "        pathlib.Path(out_f).write_text(body + '   5.  TIMINGS\\n|           Run   done at 12:36:20.751  on 12/08/2026\\n')\n"
                "    else:\n"
                "        pathlib.Path(out_f).write_text(\n"
                "            '     ***** REPEATED LINMIN FAILURE *****\\n'\n"
                "            '                    FINAL RESULTS\\n'\n"
                "            '   NSTEP       ENERGY          RMS            GMAX         NAME    NUMBER\\n'\n"
                "            '     10      -1.2345E+02     1.2000E-01     3.4000E-01     C1           1\\n'\n"
                "            '   5.  TIMINGS\\n'\n"
                "            '| Total time                 0.12 (100.0% of ALL  )\\n'\n"
                "            '|           Run   done at 12:36:20.751  on 12/08/2026\\n'\n"
                "        )\n"
                "    write_nc(r_f, with_vel=False)\n"
                "else:\n"
                "    if mode == 'md_short_nstep' and in_f.startswith('prod_part'):\n"
                "        pathlib.Path(out_f).write_text(\n"
                "            ' NSTEP =       10   TIME(PS) =       0.010  TEMP(K) =   300.00\\n'\n"
                "            ' Etot   =    -100.0000  EKtot   =      10.0000  EPtot      =    -110.0000\\n'\n"
                "            '| Final Performance Info:\\n'\n"
                "            '|           Run   done at 12:41:42.664  on 12/08/2026\\n'\n"
                "        )\n"
                "    elif mode == 'md_no_footer' and in_f.startswith('prod_part'):\n"
                "        pathlib.Path(out_f).write_text(\n"
                "            f' NSTEP = {nstlim:8d}   TIME(PS) = {nstlim * 0.001:10.3f}  TEMP(K) =   300.00\\n'\n"
                "            ' Etot   =    -100.0000  EKtot   =      10.0000  EPtot      =    -110.0000\\n'\n"
                "        )\n"
                "    elif mode == 'md_nan' and in_f.startswith('prod_part'):\n"
                "        pathlib.Path(out_f).write_text(\n"
                "            f' NSTEP = {nstlim:8d}   TIME(PS) = {nstlim * 0.001:10.3f}  TEMP(K) =   300.00\\n'\n"
                "            ' Etot   =          NaN  EKtot   =          NaN  EPtot      =          NaN\\n'\n"
                "            '| Final Performance Info:\\n'\n"
                "            '|           Run   done at 12:41:42.664  on 12/08/2026\\n'\n"
                "        )\n"
                "    elif mode == 'md_bomb' and in_f.startswith('prod_part'):\n"
                "        pathlib.Path(out_f).write_text(\n"
                "            f' NSTEP = {nstlim:8d}   TIME(PS) = {nstlim * 0.001:10.3f}\\n'\n"
                "            'SANDER BOMB in subroutine qm_check_periodic\\n'\n"
                "            '|           Run   done at 12:41:42.664  on 12/08/2026\\n'\n"
                "        )\n"
                "    else:\n"
                "        pathlib.Path(out_f).write_text(\n"
                "            f' NSTEP = {nstlim:8d}   TIME(PS) = {nstlim * 0.001:10.3f}  TEMP(K) =   300.12  PRESS =     0.0\\n'\n"
                "            ' Etot   =    -100.1234  EKtot   =      10.0000  EPtot      =    -110.1234\\n'\n"
                "            '      A V E R A G E S   O V E R      30 S T E P S\\n'\n"
                "            f' NSTEP = {nstlim:8d}   TIME(PS) = {nstlim * 0.001:10.3f}  TEMP(K) =   300.00  PRESS =     0.0\\n'\n"
                "            ' Etot   =    -100.1000  EKtot   =      10.0000  EPtot      =    -110.1000\\n'\n"
                "            '      R M S  F L U C T U A T I O N S\\n'\n"
                "            '   5.  TIMINGS\\n'\n"
                "            '| Final Performance Info:\\n'\n"
                "            '|           Run   done at 12:41:42.664  on 12/08/2026\\n'\n"
                "        )\n"
                "    if mode == 'md_bad_nc' and in_f.startswith('prod_part'):\n"
                "        pathlib.Path(r_f).write_bytes(b'CDF\\x02corrupted_bytes')\n"
                "    else:\n"
                "        write_nc(r_f, with_vel=True)\n"
                "if dump_f:\n"
                "    pathlib.Path(dump_f).write_text('\\n'.join(f'{s:8d} -2.100' for s in range(0, nstlim, 10)) + '\\n')\n",
                encoding="utf-8",
            )
            mock_sander.chmod(0o755)

            base_cmd = [
                str(runner), "gas", "w04",
                "--parts-to-run", "1",
                "--sander", str(mock_sander),
                "--emle-server", str(mock_srv),
                "--prmtop", str(REPO_ROOT / "system" / "gas.prmtop"),
                "--init-rst7", str(REPO_ROOT / "system" / "gas.rst7"),
            ]

            # 1. Minimization failure guards (missing FINAL RESULTS, SANDER BOMB, NaN)
            for bad_min_mode in ("min_no_final", "min_bomb", "min_nan"):
                env = os.environ.copy()
                env["MOCK_A24_MODE"] = bad_min_mode
                res_bad = subprocess.run(base_cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(res_bad.returncode, 0, msg=f"Expected failure for {bad_min_mode}")
                self.assertFalse((w4 / "min_done.json").exists(), msg=f"min_done.json written for {bad_min_mode}")

            # 1b. #122: CG ends on an uphill line-search point (100 kcal/mol above its lowest energy).
            min_sd_in = (w4 / "min_sd.in").read_text(encoding="utf-8")
            self.assertIn("ntmin=2, maxcyc=50", min_sd_in)
            self.assertNotIn("ntmin", (w4 / "min.in").read_text(encoding="utf-8"))
            (w4 / "min_sd.in").rename(w4 / "min_sd.in.off")   # without the polish -> refused
            env = os.environ.copy()
            env["MOCK_A24_MODE"] = "min_uphill_cg"
            res_up = subprocess.run(base_cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(res_up.returncode, 0)
            self.assertIn("100.00 kcal/mol above its lowest printed energy", res_up.stderr)
            self.assertFalse((w4 / "min_done.json").exists())
            (w4 / "min_sd.in.off").rename(w4 / "min_sd.in")
            env["MOCK_A24_MODE"] = "min_uphill_both"          # polish also ends high -> refused
            res_up = subprocess.run(base_cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(res_up.returncode, 0)
            self.assertIn("uphill final point (#122)", res_up.stderr)
            self.assertFalse((w4 / "min_done.json").exists())

            # 2. Normal AmberTools 24.8 min + eq + prod_part01 (NO 'Total wall time', NetCDF CDF\x02 .rst7 outputs);
            #    the CG ends uphill but the steepest-descent polish recovers (#122).
            env = os.environ.copy()
            env["MOCK_A24_MODE"] = "min_uphill_cg"
            res_ok = subprocess.run(base_cmd, env=env, capture_output=True, text=True)
            self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr + res_ok.stdout)
            self.assertTrue((w4 / "min_done.json").is_file())
            min_done = json.loads((w4 / "min_done.json").read_text(encoding="utf-8"))
            self.assertTrue(min_done["min_polished"])
            self.assertAlmostEqual(min_done["min_final_energy_kcal"], -251.0)
            self.assertAlmostEqual(min_done["min_lowest_energy_kcal"], -251.0)
            self.assertAlmostEqual(min_done["min_uphill_kcal"], 0.0)
            self.assertEqual(min_done["min_uphill_tol_kcal"], 5.0)
            self.assertEqual(min_done["min_energies_parsed"], 5)   # 3 CG rows + 2 polish rows
            self.assertTrue((w4 / "eq_done.json").is_file())
            self.assertTrue((w4 / "part01_done.json").is_file())
            p1_done_ok = json.loads((w4 / "part01_done.json").read_text(encoding="utf-8"))
            self.assertEqual(p1_done_ok["prmtop_sha256"], d_prepare.sha256_file(REPO_ROOT / "system" / "gas.prmtop"))
            self.assertEqual(p1_done_ok["disang_sha256"], d_prepare.sha256_file(w4 / "disang.rst"))
            self.assertEqual((w4 / "prod_part01.rst7").read_bytes()[:4], b"CDF\x02")
            self.assertNotIn("Total wall time", (w4 / "min.out").read_text(encoding="utf-8"))
            self.assertNotIn("Total wall time", (w4 / "eq.out").read_text(encoding="utf-8"))
            self.assertNotIn("Total wall time", (w4 / "prod_part01.out").read_text(encoding="utf-8"))

            # 2b. Run part02 cleanly, then verify explicit --part 1 refuses to overwrite while part02_done.json exists
            res_p2 = subprocess.run(base_cmd, capture_output=True, text=True)
            self.assertEqual(res_p2.returncode, 0, msg=res_p2.stderr + res_p2.stdout)
            self.assertTrue((w4 / "part02_done.json").is_file())
            res_overwrite = subprocess.run(base_cmd + ["--part", "1"], capture_output=True, text=True)
            self.assertNotEqual(res_overwrite.returncode, 0)
            self.assertIn("refusing to rerun part 01", res_overwrite.stderr)
            # Clean part02 so step 3 below exercises failure guards on part02
            for f in ("part02_done.json", "prod_part02.rst7", "prod_part02.out", "prod_part02.nc", "rc_prod_part02.dat"):
                (w4 / f).unlink(missing_ok=True)

            # 3. MD failure guards on part02 (short NSTEP with valid footer, missing footer, NaN, SANDER BOMB, corrupt NetCDF rst7)
            for bad_md_mode in ("md_short_nstep", "md_no_footer", "md_nan", "md_bomb", "md_bad_nc"):
                env = os.environ.copy()
                env["MOCK_A24_MODE"] = bad_md_mode
                res_bad = subprocess.run(base_cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(res_bad.returncode, 0, msg=f"Expected failure for {bad_md_mode}")
                self.assertFalse((w4 / "part02_done.json").exists(), msg=f"part02_done.json written for {bad_md_mode}")

            # 4. Direct start from a Stage B1 NetCDF (CDF\x02) init.rst7 WITH vs WITHOUT velocities (--skip-min --skip-eq)
            for with_vel, expected_irest in ((True, "irest=1, ntx=5"), (False, "irest=0, ntx=1")):
                run_nc_init = td_path / f"run_nc_init_{with_vel}"
                nc_init = td_path / f"b1_init_{with_vel}.rst7"
                with netcdf_file(str(nc_init), "w", version=2) as nc:
                    nc.createDimension("atom", 2)
                    nc.createDimension("spatial", 3)
                    v = nc.createVariable("coordinates", "d", ("atom", "spatial"))
                    v[:] = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
                    if with_vel:
                        vv = nc.createVariable("velocities", "d", ("atom", "spatial"))
                        vv[:] = np.zeros((2, 3))
                d_prepare.prepare(d_prepare.parse_args([
                    "--rc-json", str(REAL_RC_JSON),
                    "--outdir", str(run_nc_init),
                    "--phase", "gas",
                    "--windows", "4",
                    "--run-id", f"d1_nc_{int(with_vel)}",
                    "--mace-model", str(model_a),
                    "--emle-model", str(emle_mat),
                    "--min-steps", "0",
                    "--eq-steps", "0",
                    "--prod-steps", "30",
                    "--dumpave-stride", "10",
                    "--capture-stride", "10",
                ]))
                res_nc = subprocess.run(
                    [
                        str(run_nc_init / "run_window.sh"), "gas", "w04",
                        "--skip-min", "--skip-eq",
                        "--parts-to-run", "1",
                        "--sander", str(mock_sander),
                        "--emle-server", str(mock_srv),
                        "--prmtop", str(REPO_ROOT / "system" / "gas.prmtop"),
                        "--init-rst7", str(nc_init),
                    ],
                    capture_output=True, text=True,
                )
                self.assertEqual(res_nc.returncode, 0, msg=res_nc.stderr + res_nc.stdout)
                p1_in = (run_nc_init / "gas" / "w04" / "prod_part01.in").read_text(encoding="utf-8")
                self.assertIn(expected_irest, p1_in)
                p1_done = json.loads((run_nc_init / "gas" / "w04" / "part01_done.json").read_text(encoding="utf-8"))
                self.assertEqual(p1_done["irest"], 1 if with_vel else 0)

    def test_integrity_gate_dissociated_snapshot_and_bypass(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_w21"
            self._build_synthetic_run(run_dir, "water", "d1_w21", [21], n_part=400)

            syms, base_pos = _load_reactant_geom()
            w21 = run_dir / "water" / "w21"
            # Plant a w21-like dissociated snapshot: d(O3-C4)=13.15 A, d(C1-C6)=13.58 A, RC=-0.43 A
            dissoc_pos = _geom_with_bonds(base_pos, 13.15, 13.58)
            self.assertAlmostEqual(
                d_extract.compute_rc(dissoc_pos, [3, 4, 1, 6], [1.0, -1.0]), -0.43, places=6
            )
            # Align DUMPAVE step 200 to RC = -0.430, s = 26.730 so the RC/s cross-checks pass and only the integrity gate catches it
            p1_path = w21 / "rc_prod_part01.dat"
            p1_lines = p1_path.read_text(encoding="utf-8").splitlines()
            new_p1 = [
                f"{200:8d} {-0.430:10.3f} {26.730:10.3f}" if line.strip().startswith("200 ") else line
                for line in p1_lines
            ]
            p1_path.write_text("\n".join(new_p1) + "\n", encoding="utf-8")
            sdir = w21 / "snapshots" / "part01" / "step_000200"
            _write_snapshot(
                sdir, syms, dissoc_pos, part=1, md_step=200, local_step=200, dt_ps=0.001, phase="water"
            )

            # Default extraction MUST fail fast and write NO .npz / frames.extxyz / manifest
            out_fail = td_path / "ext_fail"
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "water", "--outdir", str(out_fail),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            msg = str(ctx.exception)
            self.assertIn("w21", msg)
            self.assertIn("13.1500", msg)
            self.assertIn("step=200", msg)
            self.assertFalse((out_fail / "water_ml_full.npz").exists())
            self.assertFalse((out_fail / "water_ml_decorr.npz").exists())
            self.assertFalse((out_fail / "frames.extxyz").exists())
            self.assertFalse((out_fail / "frames_pc.npz").exists())
            self.assertFalse((out_fail / "extraction_manifest.json").exists())

            # CLI main() must exit non-zero and leave no output files
            rc_code = d_extract.main([
                str(run_dir), "--phase", "water", "--outdir", str(td_path / "ext_cli_fail"),
                "--ensemble", "production", "--allow-missing-windows",
            ])
            self.assertNotEqual(rc_code, 0)
            self.assertFalse((td_path / "ext_cli_fail" / "water_ml_full.npz").exists())
            self.assertFalse((td_path / "ext_cli_fail" / "frames.extxyz").exists())

            # --allow-dissociated combined with --ensemble production MUST fail before writing anything
            out_prod_bypass = td_path / "ext_prod_bypass"
            with self.assertRaises(ValueError) as ctx_pb:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "water", "--outdir", str(out_prod_bypass),
                    "--ensemble", "production", "--allow-missing-windows", "--allow-dissociated",
                ]))
            self.assertIn("--ensemble diagnostic", str(ctx_pb.exception))
            self.assertFalse(out_prod_bypass.exists())
            rc_pb = d_extract.main([
                str(run_dir), "--phase", "water", "--outdir", str(out_prod_bypass),
                "--ensemble", "production", "--allow-missing-windows", "--allow-dissociated",
            ])
            self.assertNotEqual(rc_pb, 0)
            self.assertFalse(out_prod_bypass.exists())

            # Explicit --ensemble diagnostic --allow-dissociated bypass succeeds and quarantines downstream artifacts
            out_bypass = td_path / "ext_bypass"
            manifest = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "water", "--outdir", str(out_bypass),
                "--ensemble", "diagnostic", "--allow-missing-windows", "--allow-dissociated",
            ]))
            self.assertTrue((out_bypass / "water_ml_full.npz").is_file())
            self.assertTrue((out_bypass / "frames.extxyz").is_file())
            for npz_name in ("water_ml_full.npz", "water_ml_decorr.npz"):
                z = np.load(out_bypass / npz_name)
                self.assertEqual(str(z["ensemble"]), "diagnostic")
                self.assertTrue(bool(z["integrity_gate_bypassed"]))
                self.assertFalse(bool(z["integrity_gate_passed"]))
            disk_manifest = json.loads((out_bypass / "extraction_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_manifest["ensemble"], "diagnostic")
            self.assertTrue(disk_manifest["integrity_gate_bypassed"])
            self.assertFalse(disk_manifest["integrity_gate_passed"])
            self.assertEqual(disk_manifest["ensemble_status"], "diagnostic_bypassed")
            self.assertEqual(disk_manifest["dissociated_windows"], [21])
            self.assertEqual(disk_manifest["wham_check"]["status"], "skipped_dissociated_bypass")
            self.assertEqual(disk_manifest["wham_check"]["dissociated_windows"], [21])
            self.assertAlmostEqual(disk_manifest["max_min_bond_A"], 3.0)
            self.assertAlmostEqual(disk_manifest["warn_min_bond_A"], 2.5)

            pw21 = disk_manifest["per_window"][0]
            self.assertEqual(pw21["window_id"], 21)
            self.assertEqual(pw21["n_dissociated_captures"], 1)
            self.assertEqual(pw21["n_dissociated_restarts"], 0)
            self.assertEqual(pw21["n_dissociated_nc_frames"], 0)
            self.assertEqual(pw21["n_dissociated_total"], 1)
            self.assertEqual(pw21["n_warn_above_threshold"], 1)
            self.assertAlmostEqual(pw21["d_break_max_A"], 13.15, places=4)
            self.assertAlmostEqual(pw21["d_form_max_A"], 13.58, places=4)
            self.assertAlmostEqual(pw21["d_sum_max_A"], 26.73, places=4)
            self.assertAlmostEqual(pw21["min_reactive_bond_max_A"], 13.15, places=4)
            fd = pw21["first_dissociation"]
            self.assertIsNotNone(fd)
            self.assertEqual(fd["source"], "snapshot")
            self.assertEqual(fd["part"], 1)
            self.assertEqual(fd["step"], 200)
            self.assertAlmostEqual(fd["d_break_A"], 13.15, places=4)
            self.assertAlmostEqual(fd["d_form_A"], 13.58, places=4)
            self.assertAlmostEqual(fd["min_reactive_bond_A"], 13.15, places=4)

            # Verify extxyz carries reactive-bond info keys, selected=0 quarantine, and is refused by Stage E
            disk_frames = b2_io.read_extxyz(str(out_bypass / "frames.extxyz"))
            self.assertGreater(len(disk_frames), 0)
            labeled_frames = []
            dummy_ml = {}
            for fr in disk_frames:
                self.assertIn("d_break_A", fr["info"])
                self.assertIn("d_form_A", fr["info"])
                self.assertIn("min_reactive_bond_A", fr["info"])
                self.assertEqual(int(fr["info"]["selected"]), 0)
                fr_copy = dict(fr)
                fr_copy["info"] = dict(fr["info"], level="r2SCAN-3c", energy_vac=-7000.0, e_int=-0.1)
                labeled_frames.append(fr_copy)
                dummy_ml[str(fr["info"]["frame_id"])] = {"e_vac_mace": -7000.0, "e_int_emle": -0.1}
            centers, k_harm, temp_k = make_stage_e_input.read_rc_json(str(REAL_RC_JSON))
            with self.assertRaises(make_stage_e_input.InputError) as ctx_se:
                make_stage_e_input.build(
                    labeled_frames, dummy_ml, centers=centers, kappa=k_harm,
                    ensemble="diagnostic", run_id="d1_w21", temperature=temp_k, skip_pc_check=True,
                )
            self.assertIn("selected = 0", str(ctx_se.exception))

    def test_extract_refuses_recorded_emle_server_failures(self):
        """#102 guard 1 in d_extract: refuse parts whose done marker records emle-server failures."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_srv"
            self._build_synthetic_run(run_dir, "gas", "d1_srv", [21], n_part=400)
            args = [str(run_dir), "--phase", "gas", "--allow-missing-windows"]
            # Pre-#102 markers (no field): extraction works and reports the window as unverified
            m0 = d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "o0")]))
            self.assertEqual(m0["server_health_unverified_windows"], [21])
            w21 = run_dir / "gas" / "w21"
            for done in sorted(w21.glob("part*_done.json")):
                rec = json.loads(done.read_text(encoding="utf-8"))
                rec["emle_server_failures"] = 0
                done.write_text(json.dumps(rec), encoding="utf-8")
            m1 = d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "o1")]))
            self.assertFalse((w21 / "eq_done.json").exists())  # synthetic runs carry part markers only
            self.assertEqual(m1["server_health_unverified_windows"], [])
            done1 = w21 / "part01_done.json"
            rec = json.loads(done1.read_text(encoding="utf-8"))
            rec["emle_server_failures"] = 16596
            done1.write_text(json.dumps(rec), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "o2")]))
            self.assertIn("part01: emle_server_failures=16596", str(ctx.exception))
            self.assertFalse((td_path / "o2" / "extraction_manifest.json").exists())
            m3 = d_extract.extract(d_extract.parse_args(
                args + ["--outdir", str(td_path / "o3"), "--ensemble", "diagnostic"]))
            self.assertTrue(any("emle_server_failures=16596" in w for w in m3["warnings"]))

    def test_topology_gate_detached_h_heavy_collapse_and_migration(self):
        """#102 guard 4: whole-molecule topology of every capture (r1 w00 H loss, r0 w18 C5-C6 collapse)."""
        syms, base_pos = _load_reactant_geom()
        ref_syms, ref_partners = d_extract.load_topology_reference(REAL_REACTANT_XYZ)
        self.assertEqual(ref_partners, {6: 0, 7: 0, 8: 1, 9: 3, 10: 3, 11: 4, 12: 5, 13: 5})
        chk = lambda pos: d_extract.frame_topology_problems(syms, pos, ref_syms, ref_partners, 1.6, 1.0)
        self.assertEqual(chk(base_pos), [])
        self.assertEqual(chk(_geom_with_bonds(base_pos, 13.15, 13.58)), [])  # dissociation is not a topology break
        migr = base_pos.copy()
        migr[8] = base_pos[5] + np.array([0.0, 0.0, 1.09])  # H9 moves from C2 onto C6 (propene + ketene)
        self.assertTrue(any(x.startswith("H9:C2") for x in chk(migr)))
        far = base_pos.copy()
        far[12] = base_pos[12] + np.array([30.0, 0.0, 0.0])
        self.assertTrue(any(x.startswith("H13:") for x in chk(far)))
        stretched = base_pos.copy()
        stretched[12] = base_pos[5] + 1.8 * (base_pos[12] - base_pos[5]) / np.linalg.norm(base_pos[12] - base_pos[5])
        self.assertTrue(any("H13-C6" in x and "> 1.60" in x for x in chk(stretched)))
        self.assertIn("element order", d_extract.frame_topology_problems(
            syms[::-1], base_pos, ref_syms, ref_partners, 1.6, 1.0)[0])

        # Non-reactive heavy-atom bonds (r3 w32, #107): C2-O3 broken while every heavy pair stays > 1 A
        ref_bonds = d_extract.load_reference_heavy_bonds(REAL_REACTANT_XYZ, exclude_pairs=[(2, 3), (0, 5)])
        self.assertEqual([(i, k) for i, k, _ in ref_bonds], [(0, 1), (1, 2), (3, 4), (4, 5)])
        chk_b = lambda pos: d_extract.frame_topology_problems(
            syms, pos, ref_syms, ref_partners, 1.6, 1.0, ref_bonds=ref_bonds)
        self.assertEqual(chk_b(base_pos), [])
        for d_break, d_form in ((1.43, 5.9), (2.0, 2.0), (3.05, 1.53), (13.15, 13.58)):
            self.assertEqual(chk_b(_geom_with_bonds(base_pos, d_break, d_form)), [])  # reactive bonds exempt
        broken = base_pos.copy()
        u = (base_pos[1] - base_pos[2]) / np.linalg.norm(base_pos[1] - base_pos[2])
        broken[[1, 8]] += 1.0 * u  # pull C2 (and its H9) 1 A away from O3
        probs = chk_b(broken)
        self.assertTrue(any(x.startswith("bond C2-O3 2.36 A > 1.35 x 1.36 A") for x in probs), probs)
        self.assertEqual(chk(broken), [])  # the #105 checks alone miss it
        self.assertEqual(d_extract.frame_topology_problems(
            syms, broken, ref_syms, ref_partners, 1.6, 1.0, ref_bonds=ref_bonds, max_bond_ratio=1.8), [])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_topo"
            self._build_synthetic_run(run_dir, "gas", "d1_topo", [21], n_part=400)
            args = [str(run_dir), "--phase", "gas", "--ensemble", "production", "--allow-missing-windows"]

            # Clean synthetic run passes and records the gate
            m_ok = d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "ok")]))
            self.assertTrue(m_ok["topology_gate_passed"])
            self.assertEqual(m_ok["topology_broken_windows"], [])
            self.assertEqual(m_ok["topology_reference"]["file"], "reactant.xyz")
            self.assertEqual(m_ok["per_window"][0]["n_topology_broken"], 0)
            self.assertGreater(m_ok["per_window"][0]["n_topology_checked"], 0)

            # Plant r1-w00-like H loss in one capture: heavy atoms (and so RC, s) unchanged
            snap_dirs = sorted((run_dir / "gas" / "w21" / "snapshots").glob("part*/step_*"))
            self.assertTrue(snap_dirs)
            sdir = snap_dirs[len(snap_dirs) // 2]
            s_syms, s_pos, _ = d_extract._read_qm_from_snapshot(sdir)
            xyz_files = [f for f in sdir.glob("*.xyz") if f.name != "ptchrg.xyz"]
            self.assertTrue(xyz_files)

            def _rewrite(pos):
                body = "".join(f"{a} {x:.10f} {y:.10f} {z:.10f}\n" for a, (x, y, z) in zip(s_syms, pos))
                for f in xyz_files:
                    f.write_text(f"{len(s_syms)}\nplanted\n" + body, encoding="utf-8")
                self.assertTrue(np.allclose(d_extract._read_qm_from_snapshot(sdir)[1], pos))

            lost = s_pos.copy()
            lost[12] += np.array([33.0, 0.0, 0.0])
            lost[13] += np.array([0.0, 70.0, 0.0])
            _rewrite(lost)
            out_fail = td_path / "fail"
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args(args + ["--outdir", str(out_fail)]))
            msg = str(ctx.exception)
            self.assertIn("Topology gate failed", msg)
            self.assertIn("w21", msg)
            self.assertIn("H13", msg)
            self.assertFalse((out_fail / "extraction_manifest.json").exists())
            self.assertFalse((out_fail / "frames.extxyz").exists())
            self.assertNotEqual(d_extract.main(args + ["--outdir", str(td_path / "fail_cli")]), 0)

            # Diagnostic mode only warns and records the broken window
            m_diag = d_extract.extract(d_extract.parse_args(
                [str(run_dir), "--phase", "gas", "--ensemble", "diagnostic", "--allow-missing-windows",
                 "--outdir", str(td_path / "diag")]))
            self.assertFalse(m_diag["topology_gate_passed"])
            self.assertEqual(m_diag["topology_broken_windows"], [21])
            self.assertEqual(m_diag["per_window"][0]["n_topology_broken"], 1)
            self.assertTrue(any("Topology gate failed" in w for w in m_diag["warnings"]))

            # r0-w18-like heavy-atom collapse: C5 0.18 A from C6
            hole = s_pos.copy()
            v = (s_pos[4] - s_pos[5]) / np.linalg.norm(s_pos[4] - s_pos[5])
            hole[4] = s_pos[5] + 0.18 * v
            _rewrite(hole)
            with self.assertRaises(ValueError) as ctx2:
                d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "fail2")]))
            self.assertIn("C5-C6 0.18 A < 1.00 A", str(ctx2.exception))

            # r3-w32-like broken C2-O3 bond: RC and s unchanged, so only the bond check catches it
            cut = s_pos.copy()
            u = (s_pos[1] - s_pos[2]) / np.linalg.norm(s_pos[1] - s_pos[2])
            cut[[1, 8]] += 1.0 * u
            _rewrite(cut)
            with self.assertRaises(ValueError) as ctx3:
                d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "fail3")]))
            self.assertIn("bond C2-O3", str(ctx3.exception))
            m_loose = d_extract.extract(d_extract.parse_args(
                args + ["--outdir", str(td_path / "loose"), "--max-bond-ratio", "2.5"]))
            self.assertEqual(m_loose["max_bond_ratio"], 2.5)
            self.assertEqual([b[:2] for b in m_loose["topology_reference_bonds"]], [[1, 2], [2, 3], [4, 5], [5, 6]])
            with self.assertRaises(ValueError):
                d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "bad_r"), "--max-bond-ratio", "1.0"]))

            # Thresholds are adjustable and validated
            _rewrite(s_pos)
            d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "ok2"), "--max-xh", "1.3"]))
            with self.assertRaises(ValueError):
                d_extract.extract(d_extract.parse_args(args + ["--outdir", str(td_path / "bad"), "--max-xh", "0"]))

    def test_integrity_gate_reports_all_offending_windows(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_multi"
            self._build_synthetic_run(run_dir, "gas", "d1_multi", [4, 20, 21, 22], n_part=400)

            syms, base_pos = _load_reactant_geom()

            # Offender 1: w20 dissociated captured snapshot at part01 step 150 (d_break=5.20, d_form=5.70, RC=-0.50, s=10.90)
            w20 = run_dir / "gas" / "w20"
            p1_20 = w20 / "rc_prod_part01.dat"
            p1_20.write_text(
                "\n".join(
                    f"{150:8d} {-0.500:10.3f} {10.900:10.3f}" if ln.strip().startswith("150 ") else ln
                    for ln in p1_20.read_text(encoding="utf-8").splitlines()
                ) + "\n",
                encoding="utf-8",
            )
            _write_snapshot(
                w20 / "snapshots" / "part01" / "step_000150",
                syms, _geom_with_bonds(base_pos, 5.20, 5.70),
                part=1, md_step=150, local_step=150, dt_ps=0.001, phase="gas",
            )

            # Offender 2: w22 dissociated NetCDF (CDF\x02) boundary restart prod_part02.rst7 (d_break=8.10, d_form=8.40)
            w22 = run_dir / "gas" / "w22"
            _write_nc_rst7(w22 / "prod_part02.rst7", _geom_with_bonds(base_pos, 8.10, 8.40), version=2)
            self.assertEqual((w22 / "prod_part02.rst7").read_bytes()[:4], b"CDF\x02")

            out_fail = td_path / "ext_multi_fail"
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(out_fail),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            msg = str(ctx.exception)
            # BOTH offending windows must appear in the single error report; intact windows must not
            self.assertIn("w20", msg)
            self.assertIn("5.2000", msg)
            self.assertIn("step=150", msg)
            self.assertIn("w22", msg)
            self.assertIn("8.1000", msg)
            self.assertIn("prod_part02.rst7", msg)
            self.assertIn("[20, 22]", msg)
            self.assertNotIn("w04", msg)
            self.assertNotIn("w21", msg)
            self.assertFalse(out_fail.exists())

    def test_integrity_gate_netcdf_trajectory_and_corrupt_nc(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_nc"
            self._build_synthetic_run(run_dir, "gas", "d1_nc", [21], n_part=400)

            _, base_pos = _load_reactant_geom()
            w21 = run_dir / "gas" / "w21"
            intact_frame = _geom_with_bonds(base_pos, 1.95, 2.35)
            dissoc_frame = _geom_with_bonds(base_pos, 6.40, 6.80)

            # Captured snapshots & restarts are ALL intact; only prod_part01.nc frame 2 is dissociated
            _write_nc_traj(w21 / "prod_part01.nc", np.stack([intact_frame, intact_frame, dissoc_frame, intact_frame]))
            # Empty (0-frame) prod_part02.nc must be skipped gracefully
            _write_nc_traj(w21 / "prod_part02.nc", np.zeros((0, len(base_pos), 3), dtype=np.float32))

            out_fail = td_path / "ext_nc_fail"
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(out_fail),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            msg = str(ctx.exception)
            self.assertIn("w21", msg)
            self.assertIn("prod_part01.nc", msg)
            self.assertIn("frame_index=2", msg)
            self.assertIn("6.4000", msg)
            self.assertFalse(out_fail.exists())

            # Bypass records exact nc dissociation counts & first_dissociation (diagnostic mode required)
            out_ok = td_path / "ext_nc_bypass"
            manifest = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_ok),
                "--ensemble", "diagnostic", "--allow-missing-windows", "--allow-dissociated",
            ]))
            self.assertEqual(manifest["wham_check"]["status"], "skipped_dissociated_bypass")
            pw = manifest["per_window"][0]
            self.assertEqual(pw["n_dissociated_captures"], 0)
            self.assertEqual(pw["n_dissociated_restarts"], 0)
            self.assertEqual(pw["n_dissociated_nc_frames"], 1)
            self.assertEqual(pw["n_dissociated_total"], 1)
            fd = pw["first_dissociation"]
            self.assertEqual(fd["source"], "nc_trajectory")
            self.assertEqual(fd["path"], "prod_part01.nc")
            self.assertEqual(fd["part"], 1)
            self.assertEqual(fd["frame_index"], 2)
            self.assertIsNone(fd["step"])
            self.assertAlmostEqual(fd["d_break_A"], 6.40, places=3)
            self.assertAlmostEqual(fd["d_form_A"], 6.80, places=3)

            # Non-finite coordinates in prod_part01.nc MUST raise ValueError even with --allow-dissociated
            nan_frame = intact_frame.copy()
            nan_frame[2, 0] = np.nan
            _write_nc_traj(w21 / "prod_part01.nc", np.stack([intact_frame, nan_frame]))
            with self.assertRaises(ValueError) as ctx_nan:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_nc_nan"),
                    "--ensemble", "diagnostic", "--allow-missing-windows", "--allow-dissociated",
                ]))
            self.assertIn("non-finite", str(ctx_nan.exception).lower())

            # Corrupt NetCDF file MUST raise ValueError
            (w21 / "prod_part01.nc").write_bytes(b"NOT_A_NETCDF_FILE")
            with self.assertRaises(ValueError) as ctx_corrupt:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_nc_corrupt"),
                    "--ensemble", "diagnostic", "--allow-missing-windows", "--allow-dissociated",
                ]))
            self.assertIn("corrupt", str(ctx_corrupt.exception).lower())

    def test_integrity_gate_1based_atom_indexing_asymmetric(self):
        rc_raw = json.loads(REAL_RC_JSON.read_text(encoding="utf-8"))
        indices = d_extract.extract_reactive_bond_indices(rc_raw)
        self.assertEqual(indices, (3, 4, 1, 6))  # 1-based: O3=3, C4=4, C1=1, C6=6

        # Build an asymmetric 14-atom coordinate array where:
        #   1-based O3(idx 2)-C4(idx 3) = 1.80 A, C1(idx 0)-C6(idx 5) = 2.20 A  -> intact (min=1.80 A)
        #   0-based-as-1-based (idx 3-4) = 12.00 A, (idx 1-6) = 15.00 A          -> would look dissociated!
        coords_intact = np.zeros((14, 3), dtype=float)
        coords_intact[0] = [0.0, 0.0, 0.0]    # atom 1 (C1)
        coords_intact[1] = [0.0, 10.0, 0.0]   # atom 2 (C2)
        coords_intact[2] = [0.0, 0.0, 1.0]    # atom 3 (O3)
        coords_intact[3] = [1.80, 0.0, 1.0]   # atom 4 (C4) -> d(O3-C4) = 1.80
        coords_intact[4] = [13.80, 0.0, 1.0]  # atom 5 (C5) -> d(idx3-idx4) = 12.00
        coords_intact[5] = [2.20, 0.0, 0.0]   # atom 6 (C6) -> d(C1-C6) = 2.20
        coords_intact[6] = [0.0, 25.0, 0.0]   # atom 7 (H7) -> d(idx1-idx6) = 15.00
        d_break, d_form, d_sum, min_b = d_extract.compute_reactive_bonds(coords_intact, indices)
        self.assertAlmostEqual(d_break, 1.80, places=6)
        self.assertAlmostEqual(d_form, 2.20, places=6)
        self.assertAlmostEqual(d_sum, 4.00, places=6)
        self.assertAlmostEqual(min_b, 1.80, places=6)

        # Converse: 1-based O3-C4 = 5.50 A, C1-C6 = 5.90 A (dissociated), while shifted idx 3-4 = 1.20 A & idx 1-6 = 1.30 A
        coords_dissoc = np.zeros((14, 3), dtype=float)
        coords_dissoc[0] = [0.0, 0.0, 0.0]    # atom 1 (C1)
        coords_dissoc[1] = [0.0, 0.0, 0.0]    # atom 2 (C2)
        coords_dissoc[2] = [0.0, 0.0, 1.0]    # atom 3 (O3)
        coords_dissoc[3] = [5.50, 0.0, 1.0]   # atom 4 (C4) -> d(O3-C4) = 5.50
        coords_dissoc[4] = [6.70, 0.0, 1.0]   # atom 5 (C5) -> d(idx3-idx4) = 1.20
        coords_dissoc[5] = [5.90, 0.0, 0.0]   # atom 6 (C6) -> d(C1-C6) = 5.90
        coords_dissoc[6] = [1.30, 0.0, 0.0]   # atom 7 (H7) -> d(idx1-idx6) = 1.30
        d_break2, d_form2, _, min_b2 = d_extract.compute_reactive_bonds(coords_dissoc, indices)
        self.assertAlmostEqual(d_break2, 5.50, places=6)
        self.assertAlmostEqual(d_form2, 5.90, places=6)
        self.assertAlmostEqual(min_b2, 5.50, places=6)

        # End-to-end check inside d_extract via eq.rst7: coords_intact passes, coords_dissoc fails
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_idx"
            self._build_synthetic_run(run_dir, "gas", "d1_idx", [21], n_part=400)
            w21 = run_dir / "gas" / "w21"
            _write_ascii_rst7(w21 / "eq.rst7", coords_intact, title="asym_intact")
            m_ok = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_idx_ok"),
                "--ensemble", "production", "--allow-missing-windows",
            ]))
            self.assertTrue(m_ok["integrity_gate_passed"])

            _write_ascii_rst7(w21 / "eq.rst7", coords_dissoc, title="asym_dissoc")
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_idx_fail"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("5.5000", str(ctx.exception))
            self.assertIn("eq.rst7", str(ctx.exception))

    def test_integrity_gate_intact_geometries_and_warn_threshold(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_warn"
            self._build_synthetic_run(run_dir, "gas", "d1_warn", [0, 21], n_part=400)

            syms, base_pos = _load_reactant_geom()
            # Window 0: intact extended reactant (1.43, 5.90 A) in eq.rst7 & prod_part01.rst7 -> passes, 0 warnings
            w0 = run_dir / "gas" / "w00"
            ext_react = _geom_with_bonds(base_pos, 1.43, 5.90)
            _write_ascii_rst7(w0 / "eq.rst7", ext_react, title="ext_react")
            _write_ascii_rst7(w0 / "prod_part01.rst7", ext_react, title="ext_react_p1")

            # Window 21: intact TS (1.97, 2.31 A) in eq.rst7 + one early-warning capture at min(2.55, 2.95) = 2.55 A
            # (RC = -0.40, s = 5.50 < 5.60 so zero own-window or cross-window wall contacts)
            w21 = run_dir / "gas" / "w21"
            ts_pos = _geom_with_bonds(base_pos, 1.97, 2.31)
            _write_ascii_rst7(w21 / "eq.rst7", ts_pos, title="ts_intact")

            warn_pos = _geom_with_bonds(base_pos, 2.55, 2.95)  # RC = -0.40, s = 5.50, min = 2.55 in (2.5, 3.0]
            p1_21 = w21 / "rc_prod_part01.dat"
            p1_21.write_text(
                "\n".join(
                    f"{100:8d} {-0.400:10.3f} {5.500:10.3f}" if ln.strip().startswith("100 ") else ln
                    for ln in p1_21.read_text(encoding="utf-8").splitlines()
                ) + "\n",
                encoding="utf-8",
            )
            _write_snapshot(
                w21 / "snapshots" / "part01" / "step_000100",
                syms, warn_pos, part=1, md_step=100, local_step=100, dt_ps=0.001, phase="gas",
            )

            out_dir = td_path / "ext_warn_ok"
            manifest = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_dir),
                "--ensemble", "production", "--allow-missing-windows",
            ]))
            self.assertTrue(manifest["integrity_gate_passed"])
            self.assertFalse(manifest["integrity_gate_bypassed"])
            self.assertFalse(manifest["wall_affected"])
            self.assertEqual(manifest["ensemble_status"], "production")
            self.assertEqual(manifest["dissociated_windows"], [])

            pw = {r["window_id"]: r for r in manifest["per_window"]}
            # Window 0 extended reactant: d_form=5.90 A but min=1.43 A -> 0 warnings, 0 dissociations
            self.assertEqual(pw[0]["n_warn_above_threshold"], 0)
            self.assertEqual(pw[0]["n_dissociated_total"], 0)
            self.assertIsNone(pw[0]["first_dissociation"])
            self.assertAlmostEqual(pw[0]["d_form_max_A"], 5.90, places=4)
            self.assertLessEqual(pw[0]["min_reactive_bond_max_A"], 2.5)

            # Window 21 TS + 1 warning frame at min=2.55 A -> passes, n_warn_above_threshold == 1
            self.assertEqual(pw[21]["n_warn_above_threshold"], 1)
            self.assertEqual(pw[21]["n_dissociated_total"], 0)
            self.assertIsNone(pw[21]["first_dissociation"])
            self.assertAlmostEqual(pw[21]["min_reactive_bond_max_A"], 2.55, places=4)

    def test_sum_wall_extract_3col_npz_and_contacts(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_wall_3col"
            # Windows w21 (RC0=-0.4, r3=6.0) and w25 (RC0=0.0, r3=5.6)
            self._build_synthetic_run(run_dir, "gas", "d1_wall3", [21, 25], n_part=100, sum_wall=True)

            # 1. Clean wall-enabled run with 0 contacts passes --ensemble production with wall_affected=False & selected=1
            out_clean = td_path / "ext_wall_clean"
            m_clean = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_clean),
                "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.02",
            ]))
            self.assertTrue(m_clean["wall_enabled"])
            self.assertFalse(m_clean["wall_affected"])
            self.assertEqual(m_clean["ensemble"], "production")
            self.assertEqual(m_clean["ensemble_status"], "production")
            for npz_name in ("gas_ml_full.npz", "gas_ml_decorr.npz"):
                zc = np.load(out_clean / npz_name)
                self.assertTrue(bool(zc["wall_enabled"]))
                self.assertFalse(bool(zc["wall_affected"]))
                self.assertEqual(str(zc["ensemble"]), "production")
            clean_frames = b2_io.read_extxyz(str(out_clean / "frames.extxyz"))
            self.assertGreater(len(clean_frames), 0)
            self.assertTrue(all(int(fr["info"]["selected"]) == 1 for fr in clean_frames))

            syms, base_pos = _load_reactant_geom()
            w21 = run_dir / "gas" / "w21"
            p1_path = w21 / "rc_prod_part01.dat"
            p1_lines = p1_path.read_text(encoding="utf-8").splitlines()

            # 2. Inject exact wall contacts in w21 (r3 = 6.0 A) while keeping min(d1, d2) <= 3.0 A:
            # - steps 50, 51, 52: RC=-0.400, s=6.200 (> 6.0 -> own-window contact + cross-window contact!)
            # - step 60: RC=-0.400, s=5.800 (<= 6.0 -> 0 own-window contact, BUT > r3(w25)=5.6 with U_harm(w25)=8 < 50!)
            #   Keep step 50, 60 aligned with snapshots too.
            patched = []
            for ln in p1_lines:
                toks = ln.split()
                if toks and toks[0] in ("50", "51", "52"):
                    patched.append(f"{int(toks[0]):8d} {-0.400:10.3f} {6.200:10.3f}")
                elif toks and toks[0] == "60":
                    patched.append(f"{60:8d} {-0.400:10.3f} {5.800:10.3f}")
                else:
                    patched.append(ln)
            p1_path.write_text("\n".join(patched) + "\n", encoding="utf-8")

            # Matching intact snapshots at step 50 (2.90, 3.30 -> min=2.90<=3.0, s=6.20>6.0)
            # and step 60 (2.70, 3.10 -> min=2.70<=3.0, s=5.80<=6.0)
            pos_contact = _geom_with_bonds(base_pos, 2.90, 3.30)
            pos_cross = _geom_with_bonds(base_pos, 2.70, 3.10)
            _write_snapshot(
                w21 / "snapshots" / "part01" / "step_000050",
                syms, pos_contact, part=1, md_step=50, local_step=50, dt_ps=0.001, phase="gas",
            )
            _write_snapshot(
                w21 / "snapshots" / "part01" / "step_000060",
                syms, pos_cross, part=1, md_step=60, local_step=60, dt_ps=0.001, phase="gas",
            )
            # Restart prod_part01.rst7 & NetCDF prod_part01.nc (ntwx=30 -> 3 frames at steps 30, 60, 90)
            (w21 / "prod_part01.in").write_text(" &cntrl\n  nstlim=100, ntwx=30,\n /\n", encoding="utf-8")
            _write_ascii_rst7(w21 / "prod_part01.rst7", pos_contact, title="p1_contact")
            intact_frame = _geom_with_bonds(base_pos, 1.95, 2.35)
            _write_nc_traj(w21 / "prod_part01.nc", np.stack([intact_frame, pos_contact, intact_frame]))

            # 2a. Production mode MUST refuse wall-affected run BEFORE creating outdir or writing any files
            out_prod_fail = td_path / "ext_wall3_prod_fail"
            with self.assertRaises(ValueError) as ctx_wall_prod:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(out_prod_fail),
                    "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.02",
                ]))
            wall_err = str(ctx_wall_prod.exception)
            self.assertIn("w21", wall_err)
            self.assertIn("dumpave_contacts=3", wall_err)
            self.assertIn("geometry_contacts=3", wall_err)
            self.assertIn("cross_window_pairs=", wall_err)
            self.assertIn("--ensemble diagnostic", wall_err)
            self.assertFalse(out_prod_fail.exists())

            # 2b. Diagnostic mode succeeds, quarantines frames (selected=0), skips plain WHAM, and preserves wall arrays
            out_dir = td_path / "ext_wall3_diag"
            manifest = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_dir),
                "--ensemble", "diagnostic", "--allow-missing-windows", "--equil-ps", "0.02",
            ]))
            self.assertTrue(manifest["integrity_gate_passed"])
            self.assertEqual(manifest["ensemble"], "diagnostic")
            self.assertEqual(manifest["ensemble_status"], "diagnostic_wall_affected")
            self.assertTrue(manifest["wall_enabled"])
            self.assertTrue(manifest["wall_affected"])
            self.assertEqual(manifest["wham_check"]["status"], "skipped_wall_contacts")
            self.assertIn(21, manifest["wham_check"]["wall_contact_windows"])
            self.assertIn(25, manifest["wham_check"]["wall_contact_windows"])
            self.assertGreater(manifest["wham_check"]["n_cross_window_pairs"], 0)
            self.assertGreater(manifest["wham_check"]["n_total_wall_pairs"], 0)
            self.assertIsNone(manifest["wham_check"]["reactant_edge_warning"])
            self.assertAlmostEqual(manifest["wall_margin_A"], 5.6, places=6)
            self.assertAlmostEqual(manifest["wall_k_amber"], 50.0, places=6)
            self.assertAlmostEqual(manifest["wall_width_A"], 1.0, places=6)
            self.assertEqual(len(manifest["wall_r3_per_window"]), 46)
            self.assertAlmostEqual(manifest["wall_r3_per_window"][21], 6.0, places=6)
            self.assertAlmostEqual(manifest["wall_r3_per_window"][25], 5.6, places=6)

            # Own-window DUMPAVE contacts on w21: exactly 3 (steps 50, 51, 52 out of 180 post-equil frames)
            self.assertEqual(manifest["wall_contacts_per_window"][21], 3)
            self.assertEqual(manifest["wall_contacts_per_window"][25], 0)
            self.assertEqual(manifest["wall_contacts_total_dumpave"], 3)
            self.assertAlmostEqual(manifest["wall_contact_fraction_per_window"][21], 3.0 / 180.0, places=6)

            pw = {r["window_id"]: r for r in manifest["per_window"]}
            self.assertEqual(pw[21]["wall_contacts_dumpave"], 3)
            self.assertEqual(pw[21]["wall_contacts_captures"], 1)
            self.assertEqual(pw[21]["wall_contacts_restarts"], 1)
            self.assertEqual(pw[21]["wall_contacts_nc_frames"], 1)
            self.assertEqual(pw[21]["wall_contacts_geometries_total"], 3)
            self.assertAlmostEqual(pw[21]["wall_s_max_A"], 6.2, places=4)

            # Cross-window check: all 4 frames (steps 50, 51, 52 at s=6.2 and step 60 at s=5.8) exceed r3(w25)=5.6
            cw = manifest["wall_cross_window_contacts"]
            self.assertEqual(cw["n_frames_full"], 4)
            self.assertGreater(cw["n_cross_window_pairs_full"], 0)
            self.assertIn(25, cw["affected_windows"])
            self.assertIn(21, cw["affected_windows"])
            # Max excess: s=6.200 against r3(w25)=5.600 -> 0.600 A
            self.assertAlmostEqual(cw["max_s_minus_r3_A"], 0.6, places=4)

            # Verify BOTH full and decorr .npz files carry exact Stage E wall fields + wall_affected=True + aligned s & d_sum_A
            for npz_name in ("gas_ml_full.npz", "gas_ml_decorr.npz"):
                z = np.load(out_dir / npz_name)
                for key in (
                    "rc", "window", "centers", "kappas", "temperature",
                    "s", "d_sum_A",
                    "wall_enabled", "wall_affected", "wall_r3_per_window", "wall_k_amber", "wall_width_A",
                    "wall_contacts_per_window", "wall_retained_contacts_per_window",
                    "wall_contact_fraction_per_window",
                ):
                    self.assertIn(key, z.files, msg=f"Missing {key} in {npz_name}")
                self.assertEqual(str(z["ensemble"]), "diagnostic")
                self.assertEqual(z["s"].shape, z["rc"].shape)
                self.assertTrue(np.array_equal(z["s"], z["d_sum_A"]))
                self.assertTrue(bool(z["wall_enabled"]))
                self.assertTrue(bool(z["wall_affected"]))
                self.assertEqual(z["wall_r3_per_window"].shape, (46,))
                self.assertAlmostEqual(float(z["wall_r3_per_window"][21]), 6.0, places=6)
                self.assertAlmostEqual(float(z["wall_k_amber"]), 50.0, places=6)
                self.assertAlmostEqual(float(z["wall_width_A"]), 1.0, places=6)
                self.assertEqual(int(z["wall_contacts_per_window"][21]), 3)
                self.assertAlmostEqual(float(z["wall_contact_fraction_per_window"][21]), 3.0 / 180.0, places=6)

            z_dec = np.load(out_dir / "gas_ml_decorr.npz")
            dec_w21_mask = z_dec["window"] == 21
            expected_ret_contacts = int(np.sum(z_dec["s"][dec_w21_mask] > 6.0))
            self.assertEqual(int(z_dec["wall_retained_contacts_per_window"][21]), expected_ret_contacts)
            self.assertEqual(pw[21]["wall_contacts_retained"], expected_ret_contacts)

            # Verify frames.extxyz stamps selected=0 on ALL frames and is refused by make_stage_e_input.build
            disk_frames = b2_io.read_extxyz(str(out_dir / "frames.extxyz"))
            self.assertGreater(len(disk_frames), 0)
            labeled_frames = []
            dummy_ml = {}
            for fr in disk_frames:
                self.assertEqual(int(fr["info"]["selected"]), 0)
                fr_copy = dict(fr)
                fr_copy["info"] = dict(fr["info"], level="r2SCAN-3c", energy_vac=-7000.0)
                labeled_frames.append(fr_copy)
                dummy_ml[str(fr["info"]["frame_id"])] = {"e_vac_mace": -7000.0}
            centers, k_harm, temp_k = make_stage_e_input.read_rc_json(str(REAL_RC_JSON))
            with self.assertRaises(make_stage_e_input.InputError) as ctx_se:
                make_stage_e_input.build(
                    labeled_frames, dummy_ml, centers=centers, kappa=k_harm,
                    ensemble="diagnostic", run_id="d1_wall3", temperature=temp_k, skip_pc_check=True,
                )
            self.assertIn("selected = 0", str(ctx_se.exception))

            # Perturb snapshot s (while keeping RC identical) -> must trigger sum-coordinate s mismatch!
            _write_snapshot(
                w21 / "snapshots" / "part01" / "step_000050",
                syms, _geom_with_bonds(base_pos, 1.80, 2.20),  # RC=-0.400 matches, but s=4.000 != 6.200!
                part=1, md_step=50, local_step=50, dt_ps=0.001, phase="gas",
            )
            with self.assertRaises(ValueError) as ctx_s:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_bad_s"),
                    "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.02",
                ]))
            self.assertIn("sum-coordinate s mismatch", str(ctx_s.exception))

    def test_cross_window_only_wall_contact_refused_in_production(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_cross_only"
            # w21 (RC0=-0.4, r3=6.0) and w25 (RC0=0.0, r3=5.6)
            self._build_synthetic_run(run_dir, "gas", "d1_cross", [21, 25], n_part=100, sum_wall=True)

            syms, base_pos = _load_reactant_geom()
            w21 = run_dir / "gas" / "w21"
            p1_path = w21 / "rc_prod_part01.dat"
            # Single frame in w21 with RC=-0.400, s=5.800 (<= r3(w21)=6.0 -> 0 own-window contacts,
            # BUT > r3(w25)=5.6 with U_harm(w25)=8.0 < 50 kcal/mol -> cross-window contact only!)
            patched = [
                f"{60:8d} {-0.400:10.3f} {5.800:10.3f}" if ln.split() and ln.split()[0] == "60" else ln
                for ln in p1_path.read_text(encoding="utf-8").splitlines()
            ]
            p1_path.write_text("\n".join(patched) + "\n", encoding="utf-8")
            _write_snapshot(
                w21 / "snapshots" / "part01" / "step_000060",
                syms, _geom_with_bonds(base_pos, 2.70, 3.10),
                part=1, md_step=60, local_step=60, dt_ps=0.001, phase="gas",
            )

            out_prod = td_path / "ext_cross_prod"
            with self.assertRaises(ValueError) as ctx:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(out_prod),
                    "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.02",
                ]))
            self.assertIn("significant_cross_window_pairs=", str(ctx.exception))
            self.assertFalse(out_prod.exists())

            out_diag = td_path / "ext_cross_diag"
            m = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_diag),
                "--ensemble", "diagnostic", "--allow-missing-windows", "--equil-ps", "0.02",
            ]))
            self.assertTrue(m["wall_affected"])
            self.assertEqual(m["wall_contacts_total_dumpave"], 0)
            self.assertEqual(m["wall_contacts_total_geometries"], 0)
            self.assertGreater(m["wall_cross_window_contacts"]["n_significant_cross_window_pairs_full"], 0)
            self.assertGreater(m["wall_cross_window_contacts"]["n_cross_window_pairs_full"], 0)
            self.assertEqual(m["ensemble_status"], "diagnostic_wall_affected")
            self.assertEqual(m["wham_check"]["status"], "skipped_wall_contacts")
            self.assertIn(25, m["wham_check"]["wall_contact_windows"])
            frames = b2_io.read_extxyz(str(out_diag / "frames.extxyz"))
            self.assertTrue(all(int(fr["info"]["selected"]) == 0 for fr in frames))

    def test_eq_discarded_and_distant_cross_wall_contacts_allow_production(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_eq_discarded"
            # w00 (RC0=-2.5, r3=8.1) and w21 (RC0=-0.4, r3=6.0)
            self._build_synthetic_run(run_dir, "gas", "d1_eq_ok", [0, 21], n_part=100, sum_wall=True)
            syms, base_pos = _load_reactant_geom()
            w21 = run_dir / "gas" / "w21"
            w00 = run_dir / "gas" / "w00"

            # 1. Plant wall contact ONLY at eq.rst7 in w21 (s = 2.95 + 3.35 = 6.30 > r3=6.0,
            #    while min_bond = 2.95 <= 3.0 -> intact, NOT dissociated)
            _write_ascii_rst7(w21 / "eq.rst7", _geom_with_bonds(base_pos, 2.95, 3.35))

            # 2. Plant wall contact in DISCARDED pre-equilibration production (step 10, t=0.01 ps < equil_ps=0.03)
            #    in both DUMPAVE and capture, while all retained production (t >= 0.03 ps) is clean
            p1_path = w21 / "rc_prod_part01.dat"
            patched_21 = [
                f"{10:8d} {-0.400:10.3f} {6.200:10.3f}" if ln.split() and ln.split()[0] == "10" else ln
                for ln in p1_path.read_text(encoding="utf-8").splitlines()
            ]
            p1_path.write_text("\n".join(patched_21) + "\n", encoding="utf-8")
            _write_snapshot(
                w21 / "snapshots" / "part01" / "step_000010",
                syms, _geom_with_bonds(base_pos, 2.90, 3.30),
                part=1, md_step=10, local_step=10, dt_ps=0.001, phase="gas",
            )

            # 3. Plant a distant reactant-edge frame in w00 (RC=-2.500, s=6.500 <= r3(w00)=8.1,
            #    but > r3(w21)=6.0 with U_harm(w21)=0.5*100*2.1^2=220.5 kcal/mol -> delta_weight == 0!)
            p1_00 = w00 / "rc_prod_part01.dat"
            patched_00 = [
                f"{60:8d} {-2.500:10.3f} {6.500:10.3f}" if ln.split() and ln.split()[0] == "60" else ln
                for ln in p1_00.read_text(encoding="utf-8").splitlines()
            ]
            p1_00.write_text("\n".join(patched_00) + "\n", encoding="utf-8")
            _write_snapshot(
                w00 / "snapshots" / "part01" / "step_000060",
                syms, _geom_with_bonds(base_pos, 2.00, 4.50),
                part=1, md_step=60, local_step=60, dt_ps=0.001, phase="gas",
            )

            # Production extraction MUST succeed with wall_affected=False while recording eq/discarded/raw counts
            out_prod = td_path / "ext_eq_ok"
            m = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_prod),
                "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.03",
            ]))
            self.assertFalse(m["wall_affected"])
            self.assertEqual(m["ensemble_status"], "production")
            self.assertEqual(m["wall_contacts_total_eq"], 1)
            self.assertEqual(m["wall_contacts_total_discarded_dumpave"], 1)
            self.assertEqual(m["wall_contacts_total_discarded_geometries"], 1)
            self.assertEqual(m["wall_contacts_total_dumpave"], 0)
            self.assertEqual(m["wall_contacts_total_retained"], 0)
            self.assertEqual(m["wall_contacts_total_geometries"], 0)
            self.assertGreater(m["wall_cross_window_contacts"]["n_raw_cross_window_pairs_full"], 0)
            self.assertEqual(m["wall_cross_window_contacts"]["n_significant_cross_window_pairs_full"], 0)
            self.assertEqual(m["wall_cross_window_contacts"]["n_cross_window_pairs_full"], 0)

            w21_stat = [r for r in m["per_window"] if r["window_id"] == 21][0]
            self.assertEqual(w21_stat["wall_contacts_eq_restarts"], 1)
            self.assertEqual(w21_stat["wall_contacts_discarded_dumpave"], 1)
            self.assertEqual(w21_stat["wall_contacts_discarded_captures"], 1)
            self.assertEqual(w21_stat["wall_contacts_geometries_total"], 0)

            # Verify eq.rst7 dissociation STILL triggers the #62 reactive-bond integrity gate!
            _write_ascii_rst7(w21 / "eq.rst7", _geom_with_bonds(base_pos, 3.20, 3.60))
            with self.assertRaises(ValueError) as ctx_diss:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_eq_diss"),
                    "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.03",
                ]))
            self.assertIn("integrity gate failed", str(ctx_diss.exception))

    def test_non_divisible_netcdf_stride_and_barrier_offset_cross_window_gate(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            syms, base_pos = _load_reactant_geom()

            # 1. Non-divisible part length (125 steps, ntwx=50): Amber saves steps 50 and 100.
            #    With first retained DUMPAVE step at 60 (equil_ps=0.06), a sole wall contact
            #    at true step 50 MUST be classified as discarded (NOT retained at 62.5) both
            #    with stored NetCDF 'time' and with fallback to ntwx=50.
            run_nc = td_path / "run_nc_stride"
            self._build_synthetic_run(run_nc, "gas", "d1_nc125", [21], n_part=125, sum_wall=True)
            w21 = run_nc / "gas" / "w21"
            import shutil
            for p_rm in w21.glob("*part02*"):
                p_rm.unlink()
            if (w21 / "snapshots" / "part02").is_dir():
                shutil.rmtree(w21 / "snapshots" / "part02")
            wm = json.loads((w21 / "window_meta.json").read_text(encoding="utf-8"))
            wm["ntwx"] = 50
            (w21 / "window_meta.json").write_text(json.dumps(wm, indent=2) + "\n", encoding="utf-8")
            (w21 / "prod.in").write_text(" &cntrl\n  nstlim=125, ntwx=50,\n /\n", encoding="utf-8")
            (w21 / "prod_part01.in").write_text(" &cntrl\n  nstlim=125, ntwx=50,\n /\n", encoding="utf-8")

            # Write NetCDF with 2 frames using real Amber continuing-eq clock (1.00 ps eq -> 1.05, 1.10 ps):
            # frame 0 at production step 50 (time=1.050 ps, s=6.20 > r3=6.0) and
            # frame 1 at production step 100 (time=1.100 ps, s=4.20 <= 6.0).
            nc_path = w21 / "prod_part01.nc"
            coords_2 = np.stack([
                _geom_with_bonds(base_pos, 2.90, 3.30),
                _geom_with_bonds(base_pos, 1.90, 2.30),
            ], axis=0)
            with netcdf_file(str(nc_path), "w") as nc:
                nc.createDimension("frame", 2)
                nc.createDimension("atom", coords_2.shape[1])
                nc.createDimension("spatial", 3)
                v_c = nc.createVariable("coordinates", "f", ("frame", "atom", "spatial"))
                v_c[:] = coords_2.astype(np.float32)
                v_t = nc.createVariable("time", "f", ("frame",))
                v_t[:] = np.array([1.050, 1.100], dtype=np.float32)

            m_time = d_extract.extract(d_extract.parse_args([
                str(run_nc), "--phase", "gas", "--outdir", str(td_path / "ext_nc_time"),
                "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.06",
            ]))
            self.assertFalse(m_time["wall_affected"])
            self.assertEqual(m_time["wall_contacts_total_geometries"], 0)
            self.assertEqual(m_time["wall_contacts_total_discarded_geometries"], 1)

            # Same continuing-clock check for the exact #56 layout (start_step=0, end_step=1000,
            # ntwx=50, 20 frames at 1.05..2.00 ps -> production steps 50..1000)
            run_56 = td_path / "run_56_clock"
            self._build_synthetic_run(run_56, "gas", "d1_56clk", [21], n_part=1000, sum_wall=True)
            w21_56 = run_56 / "gas" / "w21"
            for p_rm in w21_56.glob("*part02*"):
                p_rm.unlink()
            if (w21_56 / "snapshots" / "part02").is_dir():
                shutil.rmtree(w21_56 / "snapshots" / "part02")
            wm56 = json.loads((w21_56 / "window_meta.json").read_text(encoding="utf-8"))
            wm56["ntwx"] = 50
            (w21_56 / "window_meta.json").write_text(json.dumps(wm56, indent=2) + "\n", encoding="utf-8")
            (w21_56 / "prod_part01.in").write_text(" &cntrl\n  nstlim=1000, ntwx=50,\n /\n", encoding="utf-8")
            coords_20 = np.stack(
                [_geom_with_bonds(base_pos, 2.90, 3.30)] + [_geom_with_bonds(base_pos, 1.90, 2.30)] * 19,
                axis=0,
            )
            with netcdf_file(str(w21_56 / "prod_part01.nc"), "w") as nc:
                nc.createDimension("frame", 20)
                nc.createDimension("atom", coords_20.shape[1])
                nc.createDimension("spatial", 3)
                v_c = nc.createVariable("coordinates", "f", ("frame", "atom", "spatial"))
                v_c[:] = coords_20.astype(np.float32)
                v_t = nc.createVariable("time", "f", ("frame",))
                v_t[:] = (1.0 + np.arange(1, 21, dtype=np.float32) * 0.05)

            m_56 = d_extract.extract(d_extract.parse_args([
                str(run_56), "--phase", "gas", "--outdir", str(td_path / "ext_56_ok"),
                "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.06",
            ]))
            self.assertFalse(m_56["wall_affected"])
            self.assertEqual(m_56["wall_contacts_total_geometries"], 0)
            self.assertEqual(m_56["wall_contacts_total_discarded_geometries"], 1)

            # High-precision 3D capture rounding check: DUMPAVE 3-decimal prints 6.000 (<= r3=6.0),
            # while matched retained capture has d_sum = 6.0004 > 6.0 -> MUST still refuse production!
            p1_56 = w21_56 / "rc_prod_part01.dat"
            patched_56 = [
                f"{100:8d} {-0.400:10.3f} {6.000:10.3f}" if ln.split() and ln.split()[0] == "100" else ln
                for ln in p1_56.read_text(encoding="utf-8").splitlines()
            ]
            p1_56.write_text("\n".join(patched_56) + "\n", encoding="utf-8")
            _write_snapshot(
                w21_56 / "snapshots" / "part01" / "step_000100",
                syms, _geom_with_bonds(base_pos, 2.8002, 3.2002),  # RC=-0.4000, d_sum=6.0004 > 6.0!
                part=1, md_step=100, local_step=100, dt_ps=0.001, phase="gas",
            )
            with self.assertRaises(ValueError) as ctx_rnd:
                d_extract.extract(d_extract.parse_args([
                    str(run_56), "--phase", "gas", "--outdir", str(td_path / "ext_56_rnd"),
                    "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.06",
                ]))
            self.assertIn("geometry_contacts=1", str(ctx_rnd.exception))

            # Same 125-step trajectory WITHOUT NetCDF 'time' variable -> falls back to ntwx=50 -> still step 50 discarded!
            with netcdf_file(str(nc_path), "w") as nc:
                nc.createDimension("frame", 2)
                nc.createDimension("atom", coords_2.shape[1])
                nc.createDimension("spatial", 3)
                v_c = nc.createVariable("coordinates", "f", ("frame", "atom", "spatial"))
                v_c[:] = coords_2.astype(np.float32)

            m_ntwx = d_extract.extract(d_extract.parse_args([
                str(run_nc), "--phase", "gas", "--outdir", str(td_path / "ext_nc_ntwx"),
                "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.06",
            ]))
            self.assertFalse(m_ntwx["wall_affected"])
            self.assertEqual(m_ntwx["wall_contacts_total_geometries"], 0)
            self.assertEqual(m_ntwx["wall_contacts_total_discarded_geometries"], 1)

            # 2. Barrier-offset cross-window contact (w20 at RC=-0.50, s=5.65 vs w25 r3=5.60):
            #    u_harm = 12.5 kcal/mol (< 50 kcal/mol), delta_w = 1.48e-10 (< 1e-8).
            #    MUST be refused when w25 is sampled (N_25 > 0), and allowed when w25 is unsampled (N_25 == 0).
            run_bo = td_path / "run_barrier_offset"
            self._build_synthetic_run(run_bo, "gas", "d1_bo", [20, 25], n_part=100, sum_wall=True)
            w20 = run_bo / "gas" / "w20"
            p1_20 = w20 / "rc_prod_part01.dat"
            patched_20 = [
                f"{60:8d} {-0.500:10.3f} {5.650:10.3f}" if ln.split() and ln.split()[0] == "60" else ln
                for ln in p1_20.read_text(encoding="utf-8").splitlines()
            ]
            p1_20.write_text("\n".join(patched_20) + "\n", encoding="utf-8")
            _write_snapshot(
                w20 / "snapshots" / "part01" / "step_000060",
                syms, _geom_with_bonds(base_pos, 2.575, 3.075),
                part=1, md_step=60, local_step=60, dt_ps=0.001, phase="gas",
            )

            out_bo_prod = td_path / "ext_bo_prod"
            with self.assertRaises(ValueError) as ctx_bo:
                d_extract.extract(d_extract.parse_args([
                    str(run_bo), "--phase", "gas", "--outdir", str(out_bo_prod),
                    "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.02",
                ]))
            self.assertIn("cross_window_pairs=", str(ctx_bo.exception))
            self.assertFalse(out_bo_prod.exists())

            # Remove w25 so N_25 == 0 (unsampled target window under --allow-missing-windows):
            # w25 does not enter WHAM's denominator -> production extraction MUST pass!
            import shutil
            shutil.rmtree(run_bo / "gas" / "w25")
            m_bo_single = d_extract.extract(d_extract.parse_args([
                str(run_bo), "--phase", "gas", "--outdir", str(td_path / "ext_bo_single"),
                "--ensemble", "production", "--allow-missing-windows", "--equil-ps", "0.02",
            ]))
            self.assertFalse(m_bo_single["wall_affected"])
            self.assertEqual(m_bo_single["wall_cross_window_contacts"]["n_cross_window_pairs_full"], 0)

    def test_tampered_disang_and_3col_wall_off_refused_before_writing(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_tamper"
            self._build_synthetic_run(run_dir, "gas", "d1_tamper", [21], n_part=100, sum_wall=True)
            w21 = run_dir / "gas" / "w21"
            orig_disang = (w21 / "disang.rst").read_text(encoding="utf-8")

            # 1. Tamper disang.rst after completed parts -> disang_sha256 mismatch refused before writing
            (w21 / "disang.rst").write_text(orig_disang + "\n! tampered\n", encoding="utf-8")
            out_t1 = td_path / "out_tamper_disang"
            with self.assertRaises(ValueError) as ctx1:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(out_t1),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("disang_sha256", str(ctx1.exception))
            self.assertFalse(out_t1.exists())

            # Diagnostic mode warns and records mismatch in hamiltonian_provenance
            out_t1_diag = td_path / "out_tamper_disang_diag"
            m_t1_diag = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_t1_diag),
                "--ensemble", "diagnostic", "--allow-missing-windows",
            ]))
            self.assertFalse(m_t1_diag["hamiltonian_provenance"]["verified"])
            self.assertTrue(any("disang_sha256" in m for m in m_t1_diag["hamiltonian_provenance"]["mismatches"]))

            # 2. Missing disang.rst refused before writing
            (w21 / "disang.rst").unlink()
            out_t2 = td_path / "out_missing_disang"
            with self.assertRaises(ValueError) as ctx2:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(out_t2),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("missing disang.rst", str(ctx2.exception))
            self.assertFalse(out_t2.exists())

            # 3. Tamper run_manifest.json + window_meta.json to sum_wall_enabled=False (and update disang.rst
            #    and partNN_done.json disang_sha256 to match wall-off) while DUMPAVE still has 3 columns:
            #    MUST STILL be refused before writing by the 3-col DUMPAVE vs sum_wall_enabled=False guard!
            wall_off_disang = d_prepare.format_disang([3, 4, 1, 6], [1.0, -1.0], -0.4, 50.0, sum_wall_enabled=False)
            (w21 / "disang.rst").write_text(wall_off_disang, encoding="utf-8")
            off_sha = d_prepare.sha256_file(w21 / "disang.rst")
            for tag in ("01", "02"):
                dp = w21 / f"part{tag}_done.json"
                dobj = json.loads(dp.read_text(encoding="utf-8"))
                dobj["disang_sha256"] = off_sha
                dp.write_text(json.dumps(dobj, indent=2) + "\n", encoding="utf-8")

            rm_path = run_dir / "run_manifest.json"
            rm = json.loads(rm_path.read_text(encoding="utf-8"))
            rm["sum_wall_enabled"] = False
            rm["sum_wall_margin_A"] = None
            rm["sum_wall_k_amber"] = None
            rm["sum_wall_width_A"] = None
            rm["sum_wall_r3_per_window"] = None
            rm_path.write_text(json.dumps(rm, indent=2) + "\n", encoding="utf-8")

            wm_path = w21 / "window_meta.json"
            wm = json.loads(wm_path.read_text(encoding="utf-8"))
            wm["sum_wall_enabled"] = False
            wm["sum_wall_r3_A"] = None
            wm["sum_wall_r4_A"] = None
            wm["sum_wall_k_amber"] = None
            wm_path.write_text(json.dumps(wm, indent=2) + "\n", encoding="utf-8")

            out_t3 = td_path / "out_3col_wall_off"
            with self.assertRaises(ValueError) as ctx3:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(out_t3),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("3 columns", str(ctx3.exception))
            self.assertIn("sum_wall_enabled=False", str(ctx3.exception))
            self.assertFalse(out_t3.exists())

            # Diagnostic mode warns rather than raising
            out_t3_diag = td_path / "out_3col_wall_off_diag"
            m_t3_diag = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_t3_diag),
                "--ensemble", "diagnostic", "--allow-missing-windows",
            ]))
            self.assertTrue(any("3 columns" in w and "sum_wall_enabled=False" in w for w in m_t3_diag["warnings"]))

    def test_legacy_2col_dumpave_and_no_sum_wall_compat(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_nowall"
            self._build_synthetic_run(run_dir, "gas", "d1_nowall", [4, 21], n_part=100, sum_wall=False)

            out_dir = td_path / "ext_nowall"
            manifest = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_dir),
                "--ensemble", "production", "--allow-missing-windows",
            ]))
            self.assertFalse(manifest["wall_enabled"])
            self.assertFalse(manifest["wall_affected"])
            self.assertIsNone(manifest["wall_margin_A"])
            self.assertAlmostEqual(manifest["wall_k_amber"], 0.0)
            self.assertAlmostEqual(manifest["wall_width_A"], 0.0)
            self.assertIsNone(manifest["wall_r3_per_window"])
            self.assertEqual(manifest["wall_contacts_total_dumpave"], 0)
            self.assertEqual(manifest["wall_contacts_total_retained"], 0)
            self.assertEqual(manifest["wall_cross_window_contacts"]["n_pairs_full"], 0)

            for npz_name in ("gas_ml_full.npz", "gas_ml_decorr.npz"):
                z = np.load(out_dir / npz_name)
                self.assertFalse(bool(z["wall_enabled"]))
                self.assertFalse(bool(z["wall_affected"]))
                self.assertEqual(z["wall_r3_per_window"].shape, (46,))
                self.assertTrue(np.all(np.isnan(z["wall_r3_per_window"])))
                self.assertAlmostEqual(float(z["wall_k_amber"]), 0.0)
                self.assertAlmostEqual(float(z["wall_width_A"]), 0.0)
                self.assertTrue(np.all(z["wall_contacts_per_window"] == 0))
                self.assertTrue(np.all(z["wall_retained_contacts_per_window"] == 0))
                self.assertTrue(np.all(z["wall_contact_fraction_per_window"] == 0.0))
                self.assertNotIn("s", z.files)
                self.assertNotIn("d_sum_A", z.files)

            # Wall enabled in run_manifest.json with 2-column DUMPAVE MUST fail in production mode
            run_mismatch = td_path / "run_2col_wall_on"
            self._build_synthetic_run(run_mismatch, "gas", "d1_2col_bad", [21], n_part=100, sum_wall=True)
            p1 = run_mismatch / "gas" / "w21" / "rc_prod_part01.dat"
            two_col = "\n".join(" ".join(ln.split()[:2]) for ln in p1.read_text(encoding="utf-8").splitlines()) + "\n"
            p1.write_text(two_col, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_2c:
                d_extract.extract(d_extract.parse_args([
                    str(run_mismatch), "--phase", "gas", "--outdir", str(td_path / "ext_2col_bad"),
                    "--ensemble", "production", "--allow-missing-windows",
                ]))
            self.assertIn("3-column", str(ctx_2c.exception))

            # parse_dumpave_file rejects mixed 2/3 columns and non-finite s
            mixed = td_path / "mixed.dat"
            mixed.write_text("0 -0.400 4.000\n10 -0.410\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                d_extract.parse_dumpave_file(mixed)
            nan_s = td_path / "nan_s.dat"
            nan_s.write_text("0 -0.400 nan\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                d_extract.parse_dumpave_file(nan_s)

    def test_extension_extract_backward_compat_base_grid(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            run_dir = td_path / "run_base46"
            # Complete 46-window base run prepared with REAL system/rc.json (which contains umbrella.extension!)
            self._build_synthetic_run(run_dir, "gas", "d1_base46", list(range(46)), n_part=40)

            out_auto = td_path / "ext_auto"
            manifest = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(out_auto),
                "--ensemble", "production", "--n-per-window", "2",
            ]))
            self.assertEqual(manifest["grid_mode"], "base")
            self.assertEqual(manifest["grid_arg"], "auto")
            self.assertEqual(manifest["rc_json"]["n_windows"], 46)
            self.assertEqual(manifest["missing_windows"], [])
            self.assertEqual(manifest["empty_windows"], [])
            self.assertEqual(manifest["window_order_by_center"], list(range(46)))
            self.assertEqual(len(manifest["neighbor_overlap_by_center"]), 45)
            self.assertEqual(manifest["wham_check"]["status"], "ok")
            self.assertAlmostEqual(manifest["wham_check"]["reactant_edge_A"], -2.5, places=4)
            self.assertFalse(any("missing window" in w.lower() for w in manifest["warnings"]))

            z = np.load(out_auto / "gas_ml_full.npz")
            self.assertEqual(len(z["centers"]), 46)
            self.assertEqual(str(z["grid_mode"]), "base")
            self.assertEqual(z["wall_r3_per_window"].shape, (46,))

            # Explicit --grid extended on this 46-window run flags 46..65 as missing in production mode
            with self.assertRaises(ValueError) as ctx_ext:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_force_fail"),
                    "--ensemble", "production", "--grid", "extended",
                ]))
            self.assertIn("46", str(ctx_ext.exception))

            m_ext_allow = d_extract.extract(d_extract.parse_args([
                str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_force_ok"),
                "--ensemble", "production", "--grid", "extended", "--allow-missing-windows",
                "--n-per-window", "2",
            ]))
            self.assertEqual(m_ext_allow["grid_mode"], "extended")
            self.assertEqual(m_ext_allow["rc_json"]["n_windows"], 66)
            self.assertEqual(m_ext_allow["missing_windows"], list(range(46, 66)))

            # --grid extended on an rc.json lacking umbrella.extension fails clearly
            rc_no_ext = td_path / "rc_no_ext.json"
            raw_no_ext = json.loads(REAL_RC_JSON.read_text(encoding="utf-8"))
            raw_no_ext["umbrella"].pop("extension")
            rc_no_ext.write_text(json.dumps(raw_no_ext), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_noext:
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "ext_noext_fail"),
                    "--rc-json", str(rc_no_ext), "--ensemble", "diagnostic", "--grid", "extended",
                ]))
            self.assertIn("umbrella.extension", str(ctx_noext.exception))

    def test_extension_join_center_ordering_wham_and_phase_guards(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # 1. Join & center-ordering regression on subset [0 (-2.5), 45 (+2.0), 46 (-2.6), 65 (-4.5)]
            run_join = td_path / "run_join"
            self._build_synthetic_run(run_join, "gas", "d2_join", [0, 45, 46, 65], n_part=60)
            out_join = td_path / "ext_join"
            m_join = d_extract.extract(d_extract.parse_args([
                str(run_join), "--phase", "gas", "--outdir", str(out_join),
                "--ensemble", "production", "--allow-missing-windows", "--n-per-window", "2",
            ]))
            self.assertEqual(m_join["grid_mode"], "extended")
            self.assertEqual(m_join["rc_json"]["n_windows"], 66)
            self.assertAlmostEqual(m_join["rc_json"]["reactant_edge_A"], -4.5, places=6)
            self.assertAlmostEqual(m_join["rc_json"]["product_edge_A"], 2.0, places=6)
            self.assertAlmostEqual(m_join["wall_r3_per_window"][46], 8.2, places=6)
            self.assertAlmostEqual(m_join["wall_r3_per_window"][65], 10.1, places=6)

            order = m_join["window_order_by_center"]
            self.assertEqual(len(order), 66)
            self.assertEqual(order[0], 65)
            self.assertEqual(order[-1], 45)
            idx_0 = order.index(0)
            self.assertEqual(order[idx_0 - 1], 46)
            self.assertEqual(order[idx_0 + 1], 1)

            # Neighbor overlap pairs ONLY (46, 0) — NEVER (45, 46) or (0, 45) or (65, 46)!
            ov_pairs = [
                (r["left_window_id"], r["right_window_id"]) for r in m_join["neighbor_overlap_by_center"]
            ]
            self.assertEqual(ov_pairs, [(46, 0)])
            self.assertGreater(m_join["neighbor_overlap_by_center"][0]["overlap"], 0.1)

            z_join = np.load(out_join / "gas_ml_full.npz")
            self.assertEqual(len(z_join["centers"]), 66)
            self.assertAlmostEqual(float(z_join["centers"][0]), -2.5, places=6)
            self.assertAlmostEqual(float(z_join["centers"][45]), 2.0, places=6)
            self.assertAlmostEqual(float(z_join["centers"][46]), -2.6, places=6)
            self.assertAlmostEqual(float(z_join["centers"][65]), -4.5, places=6)
            self.assertEqual(z_join["window_order_by_center"].tolist(), order)

            # --grid base MUST refuse because w46/w65 exist on disk
            with self.assertRaises(ValueError) as ctx_base:
                d_extract.extract(d_extract.parse_args([
                    str(run_join), "--phase", "gas", "--outdir", str(td_path / "ext_base_refuse"),
                    "--ensemble", "production", "--grid", "base", "--allow-missing-windows",
                ]))
            self.assertIn("w46", str(ctx_base.exception))

            # Planting water-only w66 directory under gas MUST be refused under all --grid modes
            (run_join / "gas" / "w66").mkdir()
            for gmode in ("auto", "base", "extended"):
                with self.assertRaises(ValueError) as ctx_w66:
                    d_extract.extract(d_extract.parse_args([
                        str(run_join), "--phase", "gas", "--outdir", str(td_path / f"ext_w66_{gmode}"),
                        "--ensemble", "diagnostic", "--grid", gmode,
                    ]))
                self.assertIn("w66", str(ctx_w66.exception))
            (run_join / "gas" / "w66").rmdir()

            # 2. Full 66-window extended gas run: WHAM + reactant edge at min(centers)=-4.5 (NOT centers[0]=-2.5)
            # Potential has extended reactant minimum at -3.65 A and barrier top near -0.4 A
            def _double_well_shift(_w, rc0):
                # Derivative dF/dx of a smooth double-well with minimum near -3.65 A and barrier near -0.4 A:
                # positive slope for x < -3.65 pushes left -> negative shift; negative slope for -3.65 < x < -0.4 -> positive shift?
                # Note mu = rc0 - F'(rc0) / k_harm, so:
                #   x < -3.65: F'(x) < 0 -> shift > 0 (pulls right toward -3.65)
                #   -3.65 < x < -0.4: F'(x) > 0 -> shift < 0 (pulls left toward -3.65)
                #   x > -0.4: F'(x) < 0 -> shift > 0 (pulls right toward product)
                if rc0 < -3.65:
                    return 0.04 * min(1.0, (-3.65 - rc0))
                if rc0 < -0.4:
                    return -0.04 * math.sin(math.pi * (rc0 + 3.65) / 3.25)
                return 0.03 * min(1.0, (rc0 + 0.4))

            run_full66 = td_path / "run_gas66"
            self._build_synthetic_run(
                run_full66, "gas", "d2_gas66", list(range(66)), n_part=40, mean_shift_fn=_double_well_shift
            )
            out_full66 = td_path / "ext_gas66"
            m_66 = d_extract.extract(d_extract.parse_args([
                str(run_full66), "--phase", "gas", "--outdir", str(out_full66),
                "--ensemble", "production", "--n-per-window", "2",
            ]))
            self.assertEqual(m_66["grid_mode"], "extended")
            self.assertEqual(m_66["missing_windows"], [])
            self.assertEqual(len(m_66["neighbor_overlap_by_center"]), 65)
            wc = m_66["wham_check"]
            self.assertEqual(wc["status"], "ok")
            self.assertAlmostEqual(wc["reactant_edge_A"], -4.5, places=4)
            self.assertAlmostEqual(wc["product_edge_A"], 2.0, places=4)
            # Reactant minimum near -3.65 A is strictly inside -4.5 A -> NO false edge warning!
            self.assertLess(wc["reactant_min_rc_A"], -2.8)
            self.assertGreater(wc["reactant_min_rc_A"], -4.2)
            self.assertGreater(wc["edge_margin_A"], 0.3)
            self.assertIsNone(wc["reactant_edge_warning"])

            # Verify pmf.wham & pmf.edge_diagnostic run cleanly on the emitted 66-window .npz
            d_npz = pmf.load_npz(str(out_full66 / "gas_ml_full.npz"))
            kT = pmf.KB * pmf.resolve_temperature(None, d_npz)
            edges = pmf.edges_for(d_npz["rc"])
            x_p, F_p, _ = pmf.wham(d_npz["rc"], d_npz["window"], d_npz["centers"], d_npz["kappas"], kT, edges)
            self.assertTrue(np.any(np.isfinite(F_p)))
            ed = pmf.edge_diagnostic(x_p, F_p, float(np.min(d_npz["centers"])), kT=kT)
            self.assertIsNotNone(ed)
            self.assertGreater(ed["margin"], 0.3)

            # 3. Direct run_wham_check on extended gas grid with monotonic slope -> left edge at -4.5 A (NOT -2.5)
            rc_info = d_prepare.load_and_validate_rc_json(REAL_RC_JSON)
            gas66_centers = d_prepare.phase_centers_array(rc_info, "gas", extended=True)
            rng = np.random.default_rng(101)
            k_h = rc_info["k_harmonic"]
            temp = rc_info["temperature_K"]
            rc_l, win_l = [], []
            for w, c in enumerate(gas66_centers):
                mu = float(c) - 15.0 / k_h
                rc_l.append(rng.normal(mu, math.sqrt(pmf.KB * temp / k_h), size=100))
                win_l.append(np.full(100, w, dtype=int))
            wc_edge = d_extract.run_wham_check(
                np.concatenate(rc_l), np.concatenate(win_l), gas66_centers, k_h, temp, nbins=120
            )
            self.assertEqual(wc_edge["status"], "ok")
            self.assertAlmostEqual(wc_edge["reactant_edge_A"], -4.5, places=4)
            self.assertLess(wc_edge["reactant_min_rc_A"], -4.3)
            self.assertIsNotNone(wc_edge["reactant_edge_warning"])
            self.assertIn("left edge", wc_edge["reactant_edge_warning"].lower())

            # 4. Extended water extraction (69 windows, w68 at -4.8 A, wall_r3[68] = 10.4 A)
            run_w69 = td_path / "run_wat69"
            self._build_synthetic_run(run_w69, "water", "d2_wat69", [0, 46, 68], n_part=40)
            out_w69 = td_path / "ext_wat69"
            m_w69 = d_extract.extract(d_extract.parse_args([
                str(run_w69), "--phase", "water", "--outdir", str(out_w69),
                "--ensemble", "production", "--allow-missing-windows", "--n-per-window", "2",
            ]))
            self.assertEqual(m_w69["grid_mode"], "extended")
            self.assertEqual(m_w69["rc_json"]["n_windows"], 69)
            self.assertEqual(m_w69["window_order_by_center"][0], 68)
            self.assertAlmostEqual(m_w69["wall_r3_per_window"][68], 10.4, places=6)
            z_w69 = np.load(out_w69 / "water_ml_full.npz")
            self.assertEqual(len(z_w69["centers"]), 69)
            self.assertAlmostEqual(float(z_w69["centers"][68]), -4.8, places=6)

            # 5. Extracting from a --phase both --windows all run_manifest (where sum_wall_r3_per_window is None)
            #    and from a merged base+extension run (base 46-entry sum_wall_r3_per_window + w46 on disk)
            both_manifest = json.loads((run_w69 / "run_manifest.json").read_text(encoding="utf-8"))
            both_manifest["phase"] = "both"
            both_manifest["phases"] = ["gas", "water"]
            both_manifest["n_windows_total"] = None
            both_manifest["n_windows_by_phase"] = {"gas": 66, "water": 69}
            both_manifest["windows_prepared"] = None
            both_manifest["windows_prepared_by_phase"] = {"gas": list(range(66)), "water": list(range(69))}
            both_manifest["sum_wall_r3_per_window"] = None
            both_manifest["sum_wall_r3_by_phase"] = {
                "gas": both_manifest["sum_wall_r3_by_phase"]["water"][:66],
                "water": both_manifest["sum_wall_r3_by_phase"]["water"],
            }
            (run_w69 / "run_manifest.json").write_text(json.dumps(both_manifest, indent=2), encoding="utf-8")
            m_both_w = d_extract.extract(d_extract.parse_args([
                str(run_w69), "--phase", "water", "--outdir", str(td_path / "ext_both_wat"),
                "--ensemble", "production", "--allow-missing-windows", "--n-per-window", "2",
            ]))
            self.assertEqual(m_both_w["grid_mode"], "extended")
            self.assertEqual(len(m_both_w["wall_r3_per_window"]), 69)
            self.assertAlmostEqual(m_both_w["wall_r3_per_window"][68], 10.4, places=6)

            # Merged base manifest (46-entry r3) + extension window w46 on disk resolves seamlessly under --grid auto
            merged_manifest = json.loads((run_join / "run_manifest.json").read_text(encoding="utf-8"))
            merged_manifest.pop("grid_mode", None)
            merged_manifest.pop("grid_mode_by_phase", None)
            merged_manifest.pop("n_windows_by_phase", None)
            merged_manifest.pop("windows_prepared_by_phase", None)
            merged_manifest.pop("sum_wall_r3_by_phase", None)
            merged_manifest["n_windows_total"] = 46
            merged_manifest["windows_prepared"] = list(range(46))
            merged_manifest["sum_wall_r3_per_window"] = merged_manifest["sum_wall_r3_per_window"][:46]
            (run_join / "run_manifest.json").write_text(json.dumps(merged_manifest, indent=2), encoding="utf-8")
            m_merged = d_extract.extract(d_extract.parse_args([
                str(run_join), "--phase", "gas", "--outdir", str(td_path / "ext_merged"),
                "--ensemble", "production", "--allow-missing-windows", "--n-per-window", "2",
            ]))
            self.assertEqual(m_merged["grid_mode"], "extended")
            self.assertEqual(len(m_merged["wall_r3_per_window"]), 66)
            self.assertAlmostEqual(m_merged["wall_r3_per_window"][46], 8.2, places=6)

            # 6. d_extract rejects invalid umbrella.extension in rc.json
            bad_rc = td_path / "bad_ext_rc.json"
            raw_bad = json.loads(REAL_RC_JSON.read_text(encoding="utf-8"))
            raw_bad["umbrella"]["extension"]["k_amber"] = 40.0
            bad_rc.write_text(json.dumps(raw_bad), encoding="utf-8")
            with self.assertRaises(make_stage_e_input.InputError):
                d_extract.extract(d_extract.parse_args([
                    str(run_join), "--phase", "gas", "--outdir", str(td_path / "ext_bad_rc"),
                    "--rc-json", str(bad_rc), "--ensemble", "diagnostic",
                ]))

            # 7. Extended-grid production extraction passes Stage E build() with wall_manifest
            #    and cross-window wall contacts respect active_target_mask + global-ID centers.
            join_frames = b2_io.read_extxyz(str(out_join / "frames.extxyz"))
            self.assertGreater(len(join_frames), 0)
            join_meta_by_id = {r["frame_id"]: r for r in m_join["frames"]}
            join_labelled = []
            join_ml = {}
            for fr in join_frames:
                fid = str(fr["info"]["frame_id"])
                rc_v = float(fr["info"]["rc"])
                e_vac = -7358.95 + 0.01 * rc_v
                info = dict(fr["info"], level=b2_io.LEVEL, energy_vac=e_vac)
                join_labelled.append({"symbols": fr["symbols"], "pos": fr["pos"], "arrays": {}, "info": info})
                join_ml[fid] = {
                    "e_vac_mace": e_vac + 0.001,
                    "ref_e_vac": e_vac,
                    "rc": rc_v,
                    "snapshot_sha256": join_meta_by_id[fid]["snapshot_sha256"],
                    "mace_model_sha256": m_join["mace_model_sha256"],
                }
            stage_e_ext, _ = make_stage_e_input.build(
                join_labelled,
                join_ml,
                centers=gas66_centers,
                kappa=k_h,
                selection="random",
                ensemble="production",
                run_id="d2_join",
                temperature=temp,
                mace_model_sha256=m_join["mace_model_sha256"],
                wall_manifest=m_join,
            )
            self.assertEqual(len(stage_e_ext["centers"]), 66)
            self.assertEqual(str(stage_e_ext["ensemble"]), "production")
            self.assertEqual(str(stage_e_ext["snapshot_check"]), f"passed ({len(join_frames)}/{len(join_frames)})")

            # Cross-window wall contact check on extended 66-window gas grid:
            # Frame in w46 (-2.6 A, r3=8.2 A) with s=8.15 A has 0 own-window contacts,
            # exceeds r3(w00)=8.1 A (adjacent by center at -2.5 A -> u_harm=0.5 kcal/mol, significant!),
            # while distant w45 (+2.0 A, r3=7.6 A -> u_harm=1058 kcal/mol) has 0 Boltzmann significance!
            r3_gas66 = np.abs(gas66_centers) + 5.6
            cw_ext = d_extract.compute_cross_window_wall_contacts(
                rc_arr=np.array([-2.6, -2.5, 2.0]),
                win_arr=np.array([46, 0, 45]),
                s_arr=np.array([8.15, 4.5, 4.5]),
                centers=gas66_centers,
                k_harmonic=k_h,
                wall_r3_per_window=r3_gas66,
                wall_k_amber=50.0,
                wall_width_a=1.0,
                temperature_k=temp,
            )
            self.assertEqual(cw_ext["affected_windows"], [0])
            self.assertEqual(cw_ext["significant_affected_windows"], [0])
            self.assertEqual(cw_ext["n_significant_cross_pairs"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
