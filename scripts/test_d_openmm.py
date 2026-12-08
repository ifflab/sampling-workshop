#!/usr/bin/env python3
"""Unit and integration tests for scripts/d_openmm.py (Proposal #96)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import d_extract  # noqa: E402
import d_openmm  # noqa: E402
import d_prepare  # noqa: E402
import make_stage_e_input  # noqa: E402

try:
    import openmm
    from openmm import unit

    HAS_OPENMM = True
except ImportError:
    HAS_OPENMM = False

try:
    import sire as sr
    import emle

    HAS_SIRE_EMLE = True
except ImportError:
    HAS_SIRE_EMLE = False


class TestRestraintFormulas(unittest.TestCase):
    """Verify exact OpenMM CustomCompoundBondForce energies and analytical forces."""

    @unittest.skipUnless(HAS_OPENMM, "openmm not available")
    def test_rc_umbrella_energy_and_forces(self):
        k_amber = 50.0
        rc0_A = -0.4
        iat = [3, 4, 1, 6]  # 1-based -> 0-based [2, 3, 0, 5]
        rstwt = [1.0, -1.0]

        sys_omm = openmm.System()
        for _ in range(6):
            sys_omm.addParticle(12.0)
        rc_force = d_openmm.build_rc_umbrella_force(iat, rstwt, rc0_A=rc0_A, k_amber=k_amber)
        sys_omm.addForce(rc_force)
        ctx = openmm.Context(
            sys_omm,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("Reference"),
        )

        # Test negative, zero, and positive (RC - RC0)
        for d1_A, d2_A in [(1.4, 3.5), (1.9, 2.3), (2.2, 2.6), (3.4, 1.5)]:
            pos_A = np.array(
                [
                    [0.0, 10.0, 0.0],       # atom 0 = C1 (p3)
                    [5.0, 5.0, 5.0],        # atom 1 = C2 (unused)
                    [0.0, 0.0, 0.0],        # atom 2 = O3 (p1)
                    [d1_A, 0.0, 0.0],       # atom 3 = C4 (p2)
                    [-5.0, -5.0, -5.0],     # atom 4 = C5 (unused)
                    [d2_A, 10.0, 0.0],      # atom 5 = C6 (p4)
                ],
                dtype=np.float64,
            )
            ctx.setPositions((pos_A * 0.1) * unit.nanometer)
            st = ctx.getState(getEnergy=True, getForces=True)
            e_kcal = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
            f_kcal_A = st.getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole / unit.angstrom)

            rc_A = d1_A - d2_A
            exp_e = k_amber * (rc_A - rc0_A) ** 2
            self.assertAlmostEqual(e_kcal, exp_e, places=10)

            # Analytical forces: dE/dd1 = +2*k*(rc - rc0), dE/dd2 = -2*k*(rc - rc0)
            dedrc = 2.0 * k_amber * (rc_A - rc0_A)
            # p1=(0,0,0), p2=(d1,0,0) -> F_p2x = -dedrc, F_p1x = +dedrc
            self.assertAlmostEqual(f_kcal_A[2, 0], +dedrc, places=10)
            self.assertAlmostEqual(f_kcal_A[3, 0], -dedrc, places=10)
            # p3=(0,10,0), p4=(d2,10,0) -> F_p4x = +dedrc, F_p3x = -dedrc
            self.assertAlmostEqual(f_kcal_A[0, 0], -dedrc, places=10)
            self.assertAlmostEqual(f_kcal_A[5, 0], +dedrc, places=10)
            # Unused atoms have zero force
            np.testing.assert_allclose(f_kcal_A[1], 0.0, atol=1e-12)
            np.testing.assert_allclose(f_kcal_A[4], 0.0, atol=1e-12)

    @unittest.skipUnless(HAS_OPENMM, "openmm not available")
    def test_sum_wall_exact_match_to_amber_eval_and_forces(self):
        k_amber = 50.0
        r3_A = 6.0
        width_A = 1.0
        r4_A = r3_A + width_A
        iat = [3, 4, 1, 6]

        sys_omm = openmm.System()
        for _ in range(6):
            sys_omm.addParticle(12.0)
        wall_force = d_openmm.build_sum_wall_force(iat, r3_A=r3_A, r4_A=r4_A, k_amber=k_amber)
        sys_omm.addForce(wall_force)
        ctx = openmm.Context(
            sys_omm,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("Reference"),
        )

        # Cover all 5 regimes: below r3, at r3, quadratic interior, at r4 (C1 join), linear tail > r4
        test_pairs = [
            (1.9, 2.3),  # s = 4.2 < r3
            (2.5, 3.5),  # s = 6.0 == r3
            (2.8, 3.5),  # s = 6.3 in (r3, r4)
            (3.4, 3.6),  # s = 7.0 == r4
            (3.8, 4.1),  # s = 7.9 > r4
            (5.0, 5.5),  # s = 10.5 >> r4
        ]
        eps = 1e-5
        for d1_A, d2_A in test_pairs:
            def _make_pos(a, b):
                return np.array(
                    [
                        [0.0, 10.0, 0.0],
                        [0.0, 0.0, 5.0],
                        [0.0, 0.0, 0.0],
                        [a, 0.0, 0.0],
                        [0.0, 0.0, -5.0],
                        [b, 10.0, 0.0],
                    ],
                    dtype=np.float64,
                )

            ctx.setPositions((_make_pos(d1_A, d2_A) * 0.1) * unit.nanometer)
            st = ctx.getState(getEnergy=True, getForces=True)
            e_kcal = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
            f_kcal_A = st.getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole / unit.angstrom)

            s_A = d1_A + d2_A
            exp_e = float(d_extract.eval_amber_upper_wall_kcal(s_A, r3_A, k_amber, width_A))
            self.assertAlmostEqual(e_kcal, exp_e, places=10, msg=f"Energy mismatch at s={s_A}")

            if s_A <= r3_A:
                deds = 0.0
            elif s_A <= r4_A:
                deds = 2.0 * k_amber * (s_A - r3_A)
            else:
                deds = 2.0 * k_amber * width_A
            self.assertAlmostEqual(f_kcal_A[3, 0], -deds, places=10, msg=f"Force mismatch at s={s_A}")
            self.assertAlmostEqual(f_kcal_A[2, 0], +deds, places=10)
            self.assertAlmostEqual(f_kcal_A[5, 0], -deds, places=10)
            self.assertAlmostEqual(f_kcal_A[0, 0], +deds, places=10)

            # Finite-difference check (exact away from r3 and r4 where d2E/ds2 jumps; C1 at r4 -> O(eps))
            if abs(s_A - r3_A) > 1e-3:
                ctx.setPositions((_make_pos(d1_A + eps, d2_A) * 0.1) * unit.nanometer)
                ep = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
                ctx.setPositions((_make_pos(d1_A - eps, d2_A) * 0.1) * unit.nanometer)
                em = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
                fd_f = -(ep - em) / (2.0 * eps)
                if abs(s_A - r4_A) > 1e-3:
                    self.assertAlmostEqual(f_kcal_A[3, 0], fd_f, places=6)
                else:
                    # At the C1 join s == r4, central FD has exact 0.5 * k * eps = 2.5e-4 asymmetry
                    self.assertAlmostEqual(f_kcal_A[3, 0], fd_f, delta=0.6 * k_amber * eps)


class TestRCGridAndRst7IO(unittest.TestCase):
    """Test rc.json loading (base + #76 extension), NetCDF .rst7 I/O, and NVT-only guard."""

    def test_load_rc_grid_base_and_extension(self):
        rc_path = REPO_ROOT / "system" / "rc.json"
        plan_base = d_openmm.load_rc_grid(rc_path, phase="water", windows_spec="base")
        self.assertEqual(plan_base["grid_mode"], "base")
        self.assertEqual(len(plan_base["window_indices"]), 46)
        self.assertEqual(plan_base["window_indices"][0], 0)
        self.assertEqual(plan_base["window_indices"][-1], 45)
        self.assertAlmostEqual(float(plan_base["grid_centers"][21]), -0.4, places=6)

        plan_all = d_openmm.load_rc_grid(rc_path, phase="water", windows_spec="all")
        self.assertEqual(plan_all["grid_mode"], "extended")
        self.assertEqual(len(plan_all["window_indices"]), 69)
        self.assertAlmostEqual(float(plan_all["grid_centers"][46]), -2.6, places=6)
        self.assertAlmostEqual(float(plan_all["grid_centers"][68]), -4.8, places=6)

        plan_ext = d_openmm.load_rc_grid(rc_path, phase="water", windows_spec="extension")
        self.assertEqual(plan_ext["grid_mode"], "extended")
        self.assertEqual(plan_ext["window_indices"], list(range(46, 69)))

        plan_sub = d_openmm.load_rc_grid(rc_path, phase="water", windows_spec="0,21,68")
        self.assertEqual(plan_sub["grid_mode"], "extended")
        self.assertEqual(plan_sub["window_indices"], [0, 21, 68])

        with self.assertRaises(ValueError):
            d_openmm.load_rc_grid(rc_path, phase="water", windows_spec="69")

    def test_npt_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            args = d_openmm.parse_args(
                [
                    "--outdir", td,
                    "--run-id", "test_npt",
                    "--ensemble-md", "npt",
                ]
            )
            with self.assertRaises(ValueError):
                d_openmm.run_cli(args)

    def test_netcdf_rst7_roundtrip(self):
        seed_path = REPO_ROOT / "data" / "b1" / "water_seeds" / "w21.rst7"
        orig = d_openmm.read_amber_rst7(seed_path)
        self.assertEqual(orig["coords_A"].shape, (6143, 3))
        self.assertIsNotNone(orig["velocities_A_ps"])
        self.assertIsNotNone(orig["box"])

        with tempfile.TemporaryDirectory() as td:
            out_rst = Path(td) / "rt.rst7"
            d_openmm.write_amber_netcdf_rst7(
                out_rst,
                coords_A=orig["coords_A"],
                velocities_A_ps=orig["velocities_A_ps"],
                box_lengths_angles=orig["box"],
                time_ps=12.5,
                title="roundtrip",
            )
            self.assertTrue(d_extract.is_netcdf_file(out_rst))
            coords_ext = d_extract.read_rst7_coordinates(out_rst)
            np.testing.assert_allclose(coords_ext, orig["coords_A"], atol=1e-12)

            rt = d_openmm.read_amber_rst7(out_rst)
            np.testing.assert_allclose(rt["coords_A"], orig["coords_A"], atol=1e-12)
            np.testing.assert_allclose(rt["velocities_A_ps"], orig["velocities_A_ps"], atol=1e-12)
            np.testing.assert_allclose(rt["box"][0], orig["box"][0], atol=1e-10)
            np.testing.assert_allclose(rt["box"][1], orig["box"][1], atol=1e-10)
            self.assertAlmostEqual(rt["time_ps"], 12.5, places=10)

            if HAS_SIRE_EMLE:
                mols = sr.load(str(REPO_ROOT / "system" / "water.prmtop"), str(out_rst))
                self.assertEqual(mols.num_atoms(), 6143)


class TestSireOpenMMIntegrationAndExtractRoundtrip(unittest.TestCase):
    """End-to-end integration test with real Sire/EMLE + OpenMM + d_extract.py roundtrip."""

    @unittest.skipUnless(HAS_OPENMM and HAS_SIRE_EMLE, "openmm + sire + emle required")
    def test_end_to_end_water_multipart_and_d_extract_roundtrip(self):
        # Build a physical harmonic-tether vacuum callback around the w21 AVE geometry
        # so the 14-atom solute remains intact while real EMLE embedding + OpenMM PME run!
        seed_path = REPO_ROOT / "data" / "b1" / "water_seeds" / "w21.rst7"
        prmtop_path = REPO_ROOT / "system" / "water.prmtop"
        rc_path = REPO_ROOT / "system" / "rc.json"

        rst0 = d_openmm.read_amber_rst7(seed_path)
        ref_qm_A = rst0["coords_A"][:14].copy()
        # Internal pairwise distance reference for all 91 pairs (translation/rotation invariant!)
        ref_dmat = np.linalg.norm(ref_qm_A[:, None, :] - ref_qm_A[None, :, :], axis=2)
        bonded_pairs = [(i, j) for i in range(14) for j in range(i + 1, 14) if ref_dmat[i, j] < 2.6]
        k_bond_eh_A2 = 0.25  # ~157 kcal/(mol*A^2) gentle harmonic network keeping AVE intact

        def _harmonic_vac(z_arr, xyz_qm_A):
            pos = np.asarray(xyz_qm_A, dtype=np.float64)
            e_eh = -10.0  # arbitrary finite vacuum baseline in Eh
            grad_eh_A = np.zeros_like(pos)
            for i, j in bonded_pairs:
                vec = pos[i] - pos[j]
                r = float(np.linalg.norm(vec))
                r0 = float(ref_dmat[i, j])
                dr = r - r0
                e_eh += 0.5 * k_bond_eh_A2 * dr * dr
                if r > 1e-12:
                    g = (k_bond_eh_A2 * dr / r) * vec
                    grad_eh_A[i] += g
                    grad_eh_A[j] -= g
            return e_eh, grad_eh_A * d_openmm.BOHR_TO_ANG

        calc = d_openmm.make_sire_emle_calculator(
            external_vacuum_fn=_harmonic_vac,
            device="cpu",
            emle_device="cpu",
        )
        emle_label, emle_sha = d_openmm._resolve_emle_param_path(None, emle_module=calc._emle)
        self.assertIsNotNone(emle_sha)

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "omm_water_run"
            ext_dir = Path(td) / "extracted_water"
            args = d_openmm.parse_args(
                [
                    "--rc-json", str(rc_path),
                    "--outdir", str(run_dir),
                    "--run-id", "d1_omm_test",
                    "--windows", "21",
                    "--prmtop", str(prmtop_path),
                    "--init-dir", str(REPO_ROOT / "data" / "b1" / "water_seeds"),
                    "--device", "cpu",
                    "--openmm-platform", "CPU",
                    "--eq-steps", "4",
                    "--prod-steps", "10",
                    "--parts-to-run", "2",
                    "--dumpave-stride", "5",
                    "--capture-stride", "5",
                    "--seed", "2026",
                ]
            )
            args.openmm_platform = "CPU"
            plan = d_openmm.load_rc_grid(rc_path, phase="water", windows_spec="21")
            rc_info = plan["rc_info"]
            fake_mace_sha = "a" * 64
            _, rc_sha, manifest = d_openmm.prepare_run_metadata(
                outdir=run_dir,
                rc_path=rc_path,
                rc_info=rc_info,
                grid_centers=plan["grid_centers"],
                grid_mode=plan["grid_mode"],
                window_indices=plan["window_indices"],
                run_id=args.run_id,
                mace_model_label="test_harmonic_vac",
                mace_commit="testcommit",
                mace_sha256=fake_mace_sha,
                mace_weights_sha256=None,
                emle_model_label=emle_label,
                emle_sha256=emle_sha,
                args=args,
                box_check=None,
            )

            res = d_openmm.run_window(
                wdir=run_dir / "water" / "w21",
                window_id=21,
                rc0_A=float(plan["grid_centers"][21]),
                grid_mode=plan["grid_mode"],
                rc_info=rc_info,
                rc_sha256=rc_sha,
                prmtop_path=prmtop_path,
                init_rst7_path=seed_path,
                calc=calc,
                backend_name="openmm_sire_test_harmonic",
                mace_model_ref="test_harmonic_vac",
                mace_sha256=fake_mace_sha,
                emle_sha256=emle_sha,
                args=args,
            )
            self.assertEqual(len(res["parts"]), 2)
            wdir = run_dir / "water" / "w21"

            # Verify 3-column DUMPAVE files, NetCDF restarts, done markers, and snapshots
            for p_idx, (exp_start, exp_end, exp_snaps) in enumerate(
                [(0, 10, [0, 5]), (10, 20, [10, 15])], start=1
            ):
                tag = f"{p_idx:02d}"
                lsteps, rcs, s_vals = d_extract.parse_dumpave_file(wdir / f"rc_prod_part{tag}.dat")
                self.assertIsNotNone(s_vals)
                self.assertEqual(lsteps.tolist(), [0, 5, 10])
                self.assertTrue(d_extract.is_netcdf_file(wdir / f"prod_part{tag}.rst7"))
                done = json.loads((wdir / f"part{tag}_done.json").read_text(encoding="utf-8"))
                self.assertEqual(done["status"], "completed")
                self.assertEqual(done["start_step"], exp_start)
                self.assertEqual(done["end_step"], exp_end)
                self.assertEqual(done["expected_nsteps"], 10)
                self.assertEqual(done["final_nstep"], 10)

                snap_dirs = sorted((wdir / "snapshots" / f"part{tag}").iterdir())
                self.assertEqual([p.name for p in snap_dirs], [f"step_{s:06d}" for s in exp_snaps])
                for sdir in snap_dirs:
                    for req in ("orc_job.inp", "inpfile.xyz", "ptchrg.xyz", "orc_job.engrad", "orc_job.pcgrad", "meta.json"):
                        self.assertTrue((sdir / req).is_file(), f"Missing {req} in {sdir}")

            # Verify offline EMLE replay matches captured e_emb_Eh on part01/step_000000
            snap0 = wdir / "snapshots" / "part01" / "step_000000"
            meta0 = json.loads((snap0 / "meta.json").read_text(encoding="utf-8"))
            syms0, pos0, _ = d_extract._read_qm_from_snapshot(snap0)
            q0, mm_pos0 = d_extract._read_ptchrg(snap0 / "ptchrg.xyz")
            import torch
            from emle.models import EMLE

            emle_ref = EMLE(device=torch.device("cpu"), dtype=torch.float32).eval()
            sym_to_z = {"H": 1, "C": 6, "O": 8}
            z0 = torch.tensor([sym_to_z[s] for s in syms0], dtype=torch.int64)[None]
            with torch.no_grad():
                e_replay = emle_ref(
                    z0,
                    torch.tensor(q0, dtype=torch.float32)[None],
                    torch.tensor(pos0, dtype=torch.float32)[None],
                    torch.tensor(mm_pos0, dtype=torch.float32)[None],
                    qm_charge=0,
                ).sum().item()
            self.assertAlmostEqual(e_replay, meta0["e_emb_Eh"], places=6)

            # Verify refusing to overwrite part01 when part02_done.json exists
            with self.assertRaises(ValueError):
                d_openmm._check_later_completed_parts(wdir, 1)

            # Full d_extract.py production roundtrip (with --allow-missing-windows for 1-window test)
            ext_args = d_extract.parse_args(
                [
                    str(run_dir),
                    "--phase", "water",
                    "--outdir", str(ext_dir),
                    "--ensemble", "production",
                    "--allow-missing-windows",
                    "--selection", "random",
                    "--equil-ps", "0.0",
                    "--n-per-window", "2",
                    "--seed", "2026",
                ]
            )
            ext_manifest = d_extract.extract(ext_args)
            self.assertTrue(ext_manifest["hamiltonian_provenance"]["verified"])
            self.assertTrue(ext_manifest["integrity_gate_passed"])
            self.assertFalse(ext_manifest["wall_affected"])
            self.assertEqual(len(ext_manifest["frames"]), 2)
            for row in ext_manifest["frames"]:
                self.assertTrue(row["dumpave_matched"])
                self.assertLess(row["rc_diff_A"], 1e-5)
                self.assertLess(row["s_diff_A"], 1e-5)
                self.assertGreater(row["n_mm_sites"], 500)
                self.assertEqual(len(row["snapshot_sha256"]), 64)

            # Verify frames.extxyz and frames_pc.npz exist and match snapshot_sha256
            self.assertTrue((ext_dir / "frames.extxyz").is_file())
            self.assertTrue((ext_dir / "frames_pc.npz").is_file())
            self.assertTrue((ext_dir / "water_ml_full.npz").is_file())
            self.assertTrue((ext_dir / "water_ml_decorr.npz").is_file())

            # Verify snapshot_digest matches frames_pc.npz + frames.extxyz directly
            import b2_io

            frames_out = b2_io.read_extxyz(ext_dir / "frames.extxyz")
            self.assertEqual(len(frames_out), 2)
            with np.load(ext_dir / "frames_pc.npz", allow_pickle=False) as pc:
                self.assertEqual(len(pc["frame_id"]), 2)
                self.assertGreater(len(pc["q"]), 1000)
                offsets = pc["offset"]
                for i, (fr, row) in enumerate(zip(frames_out, ext_manifest["frames"])):
                    sym_to_z = {"H": 1, "C": 6, "O": 8}
                    nums = [sym_to_z[s] for s in fr["symbols"]]
                    s0, s1 = int(offsets[i]), int(offsets[i + 1])
                    dig = make_stage_e_input.snapshot_digest(
                        nums, fr["pos"], pc["q"][s0:s1], pc["pos"][s0:s1]
                    )
                    self.assertEqual(dig, row["snapshot_sha256"])

    @unittest.skipUnless(HAS_SIRE_EMLE, "sire + emle + mace required")
    def test_direct_mace_parity_with_ase_calculator(self):
        d_openmm._allow_e3nn_safe_globals()
        import torch
        from ase import Atoms
        from e3nn import o3
        from mace.calculators import MACECalculator
        from mace.modules import ScaleShiftMACE
        from mace.modules.blocks import (
            NonLinearReadoutBlock,
            RealAgnosticInteractionBlock,
            RealAgnosticResidualInteractionBlock,
        )

        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            torch.manual_seed(1234)
            mace_mod = ScaleShiftMACE(
                r_max=5.0,
                num_bessel=8,
                num_polynomial_cutoff=5,
                max_ell=3,
                interaction_cls=RealAgnosticResidualInteractionBlock,
                interaction_cls_first=RealAgnosticInteractionBlock,
                num_interactions=2,
                num_elements=3,
                hidden_irreps=o3.Irreps("32x0e+32x1o"),
                MLP_irreps=o3.Irreps("16x0e"),
                gate=torch.nn.functional.silu,
                atomic_energies=np.array([[-13.6, -1029.0, -2042.0]], dtype=np.float32),
                avg_num_neighbors=10.0,
                atomic_numbers=[1, 6, 8],
                correlation=2,
                radial_type="bessel",
                radial_MLP=[64, 64, 64],
                atomic_inter_scale=1.0,
                atomic_inter_shift=0.0,
            ).eval()
        finally:
            torch.set_default_dtype(prev_dtype)

        rst0 = d_openmm.read_amber_rst7(REPO_ROOT / "data" / "b1" / "water_seeds" / "w21.rst7")
        xyz_qm = rst0["coords_A"][:14]
        z_arr = np.array([6, 6, 8, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)

        ase_calc = MACECalculator(models=[mace_mod], device="cpu", default_dtype="float32")
        atoms = Atoms(numbers=z_arr.tolist(), positions=xyz_qm)
        inter_vals = []

        def _hook(_m, _in, out):
            inter_vals.append(float(out["interaction_energy"].detach().cpu().item()))

        with mace_mod.register_forward_hook(_hook):
            ase_calc.calculate(atoms, properties=["energy", "forces"])
        e_ase_total = float(ase_calc.results["energy"])
        e_ase_inter = inter_vals[0]
        f_ase = np.asarray(ase_calc.results["forces"], dtype=np.float64)

        for use_inter, exp_e in [(True, e_ase_inter), (False, e_ase_total)]:
            calc = d_openmm.make_sire_emle_calculator(
                mace_module=mace_mod,
                device="cpu",
                emle_device="cpu",
                use_interaction_energy=use_inter,
            )
            calc._ensure_static_tensors(z_arr)
            e_eh, grad_eh_bohr = calc._eval_vacuum(z_arr, xyz_qm)
            e_ev = e_eh * d_openmm.HARTREE_TO_EV
            f_ev_a = -grad_eh_bohr * (d_openmm.HARTREE_TO_EV / d_openmm.BOHR_TO_ANG)
            self.assertAlmostEqual(e_ev, exp_e, places=5)
            np.testing.assert_allclose(f_ev_a, f_ase, atol=1e-5)

    def test_v2_weights_pin_respected_and_prepare_only_verifies_descriptor(self):
        v2_desc = REPO_ROOT / "models" / "stage-c-gas-v2" / "weights.json"
        if not v2_desc.is_file():
            self.skipTest("models/stage-c-gas-v2/weights.json not present")

        with tempfile.TemporaryDirectory() as td:
            args = d_openmm.parse_args(
                [
                    "--rc-json", str(REPO_ROOT / "system" / "rc.json"),
                    "--outdir", td,
                    "--run-id", "d1_omm_prep",
                    "--windows", "21",
                    "--mace-model", str(v2_desc),
                    "--prmtop", str(REPO_ROOT / "system" / "water.prmtop"),
                    "--init-dir", str(REPO_ROOT / "data" / "b1" / "water_seeds"),
                    "--device", "cpu",
                    "--prepare-only",
                ]
            )
            d_openmm.run_cli(args)
            manifest = json.loads((Path(td) / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["mace_model_sha256"], d_openmm.sha256_file(v2_desc))
            self.assertEqual(
                manifest["mace_weights_sha256"],
                d_openmm.sha256_file(v2_desc.with_name("state_dict.npz")),
            )

        from importlib.metadata import version as pkg_version

        try:
            mace_ver = pkg_version("mace-torch")
        except Exception:
            mace_ver = None
        if mace_ver is not None and mace_ver != "0.3.17":
            with self.assertRaisesRegex(ValueError, "requires mace-torch==0.3.17"):
                d_openmm.load_mace_module(v2_desc, device="cpu")


if __name__ == "__main__":
    unittest.main()
