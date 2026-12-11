"""Offline contract checks; the deterministic energy function is not an EMLE calculation."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.io import write

import c_emle


def water_frame(frame_id, reference_ev):
    atoms = Atoms("CO", positions=[[0, 0, 0], [1.35, 0, 0]])
    atoms.info.update(frame_id=frame_id, source_id="trajectory-2", window_id=5,
                      rc=-0.34, phase="water", energy_vac=-80.0,
                      energy_emb=-80.0 + reference_ev, e_int=reference_ev)
    return atoms


def stand_in(numbers, xyz, q, pos):
    np.testing.assert_array_equal(numbers, [6, 8])
    np.testing.assert_allclose(xyz, [[0, 0, 0], [1.35, 0, 0]])
    return np.array([np.dot(q, pos[:, 0]) / 100, -0.002])  # Hartree, by construction


class EmbeddingChecks(unittest.TestCase):
    def test_heldout_cli_with_variable_length_sites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            heldout = root / "test.extxyz"
            report = root / "results" / "embedding.json"
            sites = root / "labels_pc.npz"
            # Includes an unused training frame. Held-out frames are in a different order.
            np.savez(sites, frame_id=["train-only", "w1", "w2"], offset=[0, 1, 3, 6],
                     q=[1.0, .4, -.4, -.3, .2, .1],
                     pos=[[5, 0, 0], [2, 0, 0], [4, 0, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]])
            gas = Atoms("C", positions=[[0, 0, 0]])
            gas.info.update(frame_id="gas-only", phase="gas")
            # Independent eV values for +0.003 and -0.010 Hartree with signed offsets.
            write(heldout, [water_frame("w2", 0.081634158737964 - .020), gas,
                            water_frame("w1", -0.27211386245988 + .010)], format="extxyz")
            args = ["c_emle", str(heldout), "--charges", str(sites), "--output", str(report)]
            with patch.object(sys, "argv", args), patch.object(c_emle, "default_emle", return_value=stand_in):
                c_emle.main()
            result = json.loads(report.read_text(encoding="utf-8"))
            for record, path in [(result["inputs"]["test"], heldout),
                                 (result["inputs"]["point_charge_sidecars"][0], sites)]:
                self.assertEqual(record, {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            self.assertEqual(result["runtime"]["packages"]["numpy"], np.__version__)

            frame = water_frame("w2", 0.0)
            frame.info["source_id"] = "002"
            write(heldout, frame, format="extxyz")
            with patch.object(sys, "argv", args), patch.object(c_emle, "default_emle", return_value=stand_in):
                with self.assertRaisesRegex(ValueError, "ambiguous source_id"):
                    c_emle.main()

        first, second = result["frames"]
        self.assertEqual([first["frame_id"], second["frame_id"]], ["w2", "w1"])
        self.assertEqual([first["n_mm_sites"], second["n_mm_sites"]], [3, 2])
        self.assertEqual((first["source_id"], first["window_id"], first["phase"]),
                         ("trajectory-2", "5", "water"))
        self.assertAlmostEqual(first["rc_A"], -.34)
        self.assertAlmostEqual(first["predicted_eV"], .081634158737964)
        self.assertAlmostEqual(first["error_eV"], .020)
        self.assertAlmostEqual(second["error_eV"], -.010)
        self.assertEqual(result["n_water_frames"], 2)
        self.assertAlmostEqual(result["mae_eV"], .015)
        self.assertAlmostEqual(result["mae_kcal_mol"], .345908217459285)
        self.assertFalse(result["threshold_exceeded"])

    def test_custom_model_and_alpha_mode_reach_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            heldout, sites, report, mat = root / "t.extxyz", root / "pc.npz", root / "r.json", root / "custom.mat"
            np.savez(sites, frame_id=["w1"], offset=[0, 1], q=[.4], pos=[[2, 0, 0]])
            write(heldout, [water_frame("w1", 0.0)], format="extxyz")
            mat.write_bytes(b"stand-in model")
            args = ["c_emle", str(heldout), "--charges", str(sites), "--output", str(report),
                    "--emle-model", str(mat), "--alpha-mode", "reference"]
            with patch.object(sys, "argv", args), patch.object(c_emle, "default_emle", return_value=stand_in) as made:
                c_emle.main()
            made.assert_called_once_with("cpu", mat, "reference")
            result = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(result["alpha_mode"], "reference")
            self.assertEqual(result["emle_model"]["sha256"], hashlib.sha256(b"stand-in model").hexdigest())

    def test_equal_rc_and_site_count_do_not_imply_identical_inputs(self):
        from make_stage_e_input import snapshot_digest

        frames = [water_frame("a", 0.), water_frame("b", 0.)]
        charges = np.array([-.5, .5])
        positions = np.array([[2., 0., 0.], [3., 0., 0.]])
        sites = {"a": (charges, positions), "b": (charges, positions + [0., 1., 0.])}
        first, second = c_emle.evaluate(frames, sites, stand_in)["frames"]
        self.assertEqual(first["rc_A"], second["rc_A"])
        self.assertEqual(first["n_mm_sites"], second["n_mm_sites"])
        self.assertEqual(first["solute_sha256"], second["solute_sha256"])
        self.assertNotEqual(first["snapshot_sha256"], second["snapshot_sha256"])
        self.assertEqual(first["snapshot_sha256"], snapshot_digest(
            frames[0].numbers, frames[0].positions, charges, positions))

    def test_large_mae_and_inconsistent_labels(self):
        frame = water_frame("a", -.25)
        frame.info["e_int"] += 5e-5  # within the B2 rounding tolerance used by c_prepare
        sites = {"a": (np.array([1.]), np.zeros((1, 3)))}
        result = c_emle.evaluate([frame], sites, lambda *args: np.zeros(2))
        self.assertTrue(result["threshold_exceeded"])
        frame.info["e_int"] = .25
        with self.assertRaisesRegex(ValueError, "e_int differs"):
            c_emle.evaluate([frame], sites, stand_in)

    def test_absent_water_or_sites_fail(self):
        with self.assertRaisesRegex(ValueError, "No held-out water"):
            c_emle.evaluate([], {}, stand_in)
        with self.assertRaisesRegex(ValueError, "missing B2"):
            c_emle.evaluate([water_frame("a", 0)], {}, stand_in)
        with self.assertRaisesRegex(ValueError, "no embedding sites"):
            c_emle.evaluate([water_frame("a", 0)], {"a": (np.zeros(0), np.zeros((0, 3)))}, stand_in)

    def test_invalid_or_duplicate_csr_records_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pc.npz"
            q = [0.1, -0.1]
            pos = np.zeros((2, 3))
            np.savez(path, frame_id=[4, 5], offset=[0, 3, 2], q=q, pos=pos)
            with self.assertRaisesRegex(ValueError, "offsets must partition"):
                c_emle.load_charge_sites([path])
            np.savez(path, frame_id=[4], offset=[0, 2], q=q, pos=pos)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                c_emle.load_charge_sites([path, path])


if __name__ == "__main__":
    unittest.main()
