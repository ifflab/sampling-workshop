#!/usr/bin/env python3
"""Offline unit and integration tests for Stage D (d_prepare, d_orca_capture, d_extract).

Pure numpy + scipy + stdlib — requires no GPU, sander, emle-server, or MACE.
"""

import csv
import getpass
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


def _geom_with_rc(base_pos: np.ndarray, target_rc: float) -> np.ndarray:
    """Shift atom C4 (index 3) along O3->C4 vector so d(O3-C4) - d(C1-C6) == target_rc."""
    pos = base_pos.copy()
    d_c1_c6 = float(np.linalg.norm(pos[0] - pos[5]))
    desired_o3_c4 = target_rc + d_c1_c6
    vec = pos[3] - pos[2]
    vec = vec / np.linalg.norm(vec)
    # Keep desired bond length positive by adjusting C1-C6 if needed
    if desired_o3_c4 < 0.8:
        desired_o3_c4 = 1.4
        desired_c1_c6 = desired_o3_c4 - target_rc
        v16 = pos[5] - pos[0]
        v16 = v16 / np.linalg.norm(v16)
        pos[5] = pos[0] + desired_c1_c6 * v16
    pos[3] = pos[2] + desired_o3_c4 * vec
    return pos


def _write_snapshot(step_dir: Path, symbols, pos, part: int, md_step: int, dt_ps: float,
                    phase: str, energy_eh: float = -0.123456789012):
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

    meta = {
        "call_index": md_step,
        "local_step": md_step,
        "md_step": md_step,
        "time_ps": round(md_step * dt_ps, 9),
        "part": part,
        "n_mm_sites": n_mm,
        "server_energy_Eh": energy_eh,
        "files": ["orc_job.inp", "inpfile.xyz", "orc_job.engrad"] + (["ptchrg.xyz"] if phase == "water" else []),
    }
    (step_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


class TestStageDPrepare(unittest.TestCase):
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

        # qmcut=12.0 fails on current 31 A box
        chk12 = d_prepare.check_water_box_qmcut(rc_info, REPO_ROOT / "system" / "water.rst7", qmcut=12.0)
        self.assertTrue(chk12["checked"])
        self.assertFalse(chk12["passed"])
        self.assertLess(chk12["max_safe_qmcut_A"], 10.0)

        # qmcut=9.0 passes on current 31 A box
        chk9 = d_prepare.check_water_box_qmcut(rc_info, REPO_ROOT / "system" / "water.rst7", qmcut=9.0)
        self.assertTrue(chk9["passed"])

        # Larger box (a = 45.0 A truncated octahedron -> height 36.74 A) passes qmcut=12.0
        h_big = d_prepare.triclinic_min_height([45.0, 45.0, 45.0, 109.471219, 109.471219, 109.471219])
        self.assertGreater(h_big, 6.5 + 24.0)

    def test_prepare_real_rc_json_and_hygiene(self):
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td) / "run_d1"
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
            self.assertEqual(manifest["n_windows_total"], 46)
            self.assertEqual(len(manifest["windows_prepared"]), 46)
            self.assertEqual(
                manifest["rc_json_sha256"],
                d_prepare.sha256_file(REAL_RC_JSON),
            )
            self.assertTrue((outdir / "rc.json").is_file())
            self.assertTrue((outdir / "run_window.sh").is_file())
            self.assertTrue((outdir / "d_orca_capture.py").is_file())

            # Verify 46 windows exist for both gas and water
            for phase in ("gas", "water"):
                dirs = sorted((outdir / phase).glob("w*"))
                self.assertEqual(len(dirs), 46)

            # Check w04 (RC0 = -2.1) disang and mdin details
            w04_gas = outdir / "gas" / "w04"
            disang = (w04_gas / "disang.rst").read_text(encoding="utf-8")
            self.assertIn("iat=3,4,1,6,", disang)
            self.assertIn("rstwt=1,-1,", disang)
            self.assertIn("r1=-12.1000, r2=-2.1000, r3=-2.1000, r4=7.9000,", disang)
            self.assertIn("rk2=50.0000, rk3=50.0000,", disang)

            gas_prod = (w04_gas / "prod.in").read_text(encoding="utf-8")
            self.assertIn("ntb=0, igb=0, cut=999.0,", gas_prod)
            self.assertIn("ntc=1, ntf=1,", gas_prod)
            self.assertIn("qmcut=999.0,", gas_prod)
            self.assertIn("DUMPAVE=rc_prod.dat", gas_prod)
            self.assertIn("irest=0, ntx=1,", gas_prod)

            gas_rst = (w04_gas / "prod_restart.in").read_text(encoding="utf-8")
            self.assertIn("irest=1, ntx=5,", gas_rst)
            self.assertNotIn("tempi=", gas_rst)

            w04_wat = outdir / "water" / "w04"
            wat_prod = (w04_wat / "prod.in").read_text(encoding="utf-8")
            self.assertIn("ntb=1, ntp=0,", wat_prod)  # NVT default
            self.assertIn("ntc=2, ntf=2, noshakemask=':AVE',", wat_prod)
            self.assertIn("qmcut=12.00,", wat_prod)
            self.assertIn("qmmm_int=1,", wat_prod)
            self.assertIn("adjust_q=0,", wat_prod)
            self.assertIn("qmshake=0,", wat_prod)

            # Check NPT option
            outdir_npt = Path(td) / "run_npt"
            d_prepare.prepare(d_prepare.parse_args([
                "--rc-json", str(REAL_RC_JSON),
                "--outdir", str(outdir_npt),
                "--phase", "water",
                "--windows", "4",
                "--run-id", "d1_npt",
                "--ensemble-md", "npt",
                "--qmcut", "9.0",
                "--strict-box",
            ]))
            npt_prod = (outdir_npt / "water" / "w04" / "prod_restart.in").read_text(encoding="utf-8")
            self.assertIn("ntb=2, ntp=1, barostat=2, pres0=1.0,", npt_prod)
            npt_min = (outdir_npt / "water" / "w04" / "min.in").read_text(encoding="utf-8")
            self.assertIn("ntb=1, ntp=0,", npt_min)

            # Hygiene check: zero usernames or absolute user-home prefixes in generated files
            user = getpass.getuser()
            home_prefixes = ["/" + "home/", "/" + "Users/"]
            forbidden = home_prefixes + ([user] if len(user) >= 3 else [])
            for fpath in outdir.rglob("*"):
                if fpath.is_file():
                    txt = fpath.read_text(encoding="utf-8", errors="ignore")
                    for bad_tok in forbidden:
                        self.assertNotIn(bad_tok, txt, f"Leaked {bad_tok!r} in {fpath}")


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
                             tilted_left: bool = False, sparse_window=None):
        syms, base_pos = _load_reactant_geom()
        centers, k_harm, _ = make_stage_e_input.read_rc_json(str(REAL_RC_JSON))

        d_prepare.prepare(d_prepare.parse_args([
            "--rc-json", str(REAL_RC_JSON),
            "--outdir", str(root),
            "--phase", phase,
            "--windows", ",".join(str(w) for w in windows),
            "--run-id", run_id,
            "--mace-model", "models/stage-c.model",
            "--mace-commit", "abc123def",
            "--prod-steps", "400",
            "--dumpave-stride", "1",
            "--capture-stride", "10",
            "--qmcut", "9.0",
        ]))

        rng = np.random.default_rng(77)
        for w in windows:
            wdir = root / phase / f"w{w:02d}"
            rc0 = float(centers[w])
            # Bias shift if testing reactant-minimum edge warning
            mean_shift = -0.05 if (tilted_left and rc0 < -0.5) else 0.0
            # Generate 2 parts x 400 steps with mild correlation (phi=0.6)
            n_part = 400
            series = np.zeros(2 * n_part)
            series[0] = rng.normal(0.0, 0.04)
            for i in range(1, len(series)):
                series[i] = 0.6 * series[i - 1] + rng.normal(0.0, 0.032)
            rc_vals = rc0 + mean_shift + series

            # Part 1 (with duplicate step-0 row to test irest=0 dedup)
            p1_lines = [f"{0:8d} {rc_vals[0]:10.3f}"] + [
                f"{st:8d} {rc_vals[st]:10.3f}" for st in range(n_part)
            ]
            (wdir / "rc_prod_part01.dat").write_text("\n".join(p1_lines) + "\n", encoding="utf-8")
            (wdir / "part01_done.json").write_text(
                json.dumps({"part": 1, "step_offset": 0, "nstlim": n_part}), encoding="utf-8"
            )

            # Part 2 (restart, no duplicate step-0 row)
            p2_lines = [
                f"{st:8d} {rc_vals[n_part + st]:10.3f}" for st in range(n_part)
            ]
            (wdir / "rc_prod_part02.dat").write_text("\n".join(p2_lines) + "\n", encoding="utf-8")
            (wdir / "part02_done.json").write_text(
                json.dumps({"part": 2, "step_offset": n_part, "nstlim": n_part}), encoding="utf-8"
            )

            # Write captured snapshots every 10 steps (or only 3 for sparse_window)
            snap_steps = [200, 400, 600] if (sparse_window is not None and w == sparse_window) else list(range(0, 2 * n_part, 10))
            for gstep in snap_steps:
                part = 1 if gstep < n_part else 2
                sdir = wdir / "snapshots" / f"part{part:02d}" / f"step_{gstep:06d}"
                pos = _geom_with_rc(base_pos, float(rc_vals[gstep]))
                _write_snapshot(sdir, syms, pos, part=part, md_step=gstep, dt_ps=0.001, phase=phase)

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
                ]))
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
                    "--run-id", "b1_seed", "--ensemble", "production",
                ]))

            # Perturb one captured snapshot's inpfile.xyz so RC mismatches DUMPAVE by > 0.002 A
            syms, base_pos = _load_reactant_geom()
            sdir = run_dir / "gas" / "w04" / "snapshots" / "part01" / "step_000200"
            bad_pos = _geom_with_rc(base_pos, 0.5)
            _write_snapshot(sdir, syms, bad_pos, part=1, md_step=200, dt_ps=0.001, phase="gas")
            with self.assertRaises(ValueError):
                d_extract.extract(d_extract.parse_args([
                    str(run_dir), "--phase", "gas", "--outdir", str(td_path / "out_badrc"),
                    "--ensemble", "production", "--n-per-window", "100",
                ]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
