"""Check Stage C vacuum metrics and snapshot IDs without loading a MACE model."""

import csv
import io
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from c_mace_eval import evaluate, frame_errors, summarize, vacuum_reference


class SnapshotIntegrationTest(unittest.TestCase):
    def test_native_stage_e_inputs(self):
        from ase import Atoms
        from ase.calculators.lj import LennardJones
        from ase.io import write
        from make_stage_e_input import read_mace_csv, snapshot_digest

        numbers = [6, 6, 6, 8, 1]
        xyz = np.array([[0, 0, 0], [1.4, 0, 0], [2.5, 1, 0], [3.5, 0, 0], [0, 1, 0]])
        q, site_pos = np.array([-0.8, 0.4]), np.array([[5.0, 0, 0], [6.0, 0, 0]])
        frames = []
        for frame_id, phase in [("g", "gas"), ("w", "water"), ("h", "water")]:
            atoms = Atoms(numbers=numbers, positions=xyz)
            if frame_id == "h":
                atoms.positions[-1, 1] += 0.02  # Hydrogen is outside the RC bonds.
            atoms.info.update(frame_id=frame_id, source_id="s", phase=phase, window_id=0,
                              level="synthetic", rc=0.0, REF_energy=0.0)
            atoms.arrays["REF_forces"] = np.zeros((len(atoms), 3))
            frames.append(atoms)
        stream = io.StringIO()
        write(stream, frames, format="extxyz")
        data = stream.getvalue()
        sites = {key: (q, site_pos) for key in ("w", "h")}
        gas, water, moved = evaluate(io.StringIO(data), LennardJones(), sites)
        solute = snapshot_digest(numbers, xyz)
        self.assertEqual(gas["solute_sha256"], solute)
        self.assertEqual(gas["snapshot_sha256"], solute)
        self.assertEqual(water["solute_sha256"], solute)
        self.assertEqual(water["snapshot_sha256"], snapshot_digest(numbers, xyz, q, site_pos))
        self.assertNotEqual(moved["solute_sha256"], water["solute_sha256"])
        self.assertNotEqual(moved["snapshot_sha256"], water["snapshot_sha256"])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mace_frames.csv"
            with path.open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(gas))
                writer.writeheader()
                writer.writerows([gas, water, moved])
            exported = read_mace_csv(path)
        self.assertEqual(exported["w"]["snapshot_sha256"], water["snapshot_sha256"])
        _, standalone_water, _ = evaluate(io.StringIO(data), LennardJones())
        self.assertEqual(standalone_water["solute_sha256"], solute)
        self.assertEqual(standalone_water["snapshot_sha256"], "")
        self.assertEqual(standalone_water["predicted_energy_eV"], water["predicted_energy_eV"])
        with self.assertRaisesRegex(ValueError, "point-charge record"):
            evaluate(io.StringIO(data), LennardJones(), {})

    def test_original_b2_precision_and_paired_labels(self):
        from ase import Atoms
        from ase.calculators.lj import LennardJones
        from b2_io import read_extxyz, write_extxyz
        from make_stage_e_input import snapshot_digest

        # The original 10-place B2 file includes ties at the digest's 8th decimal.
        frame = {
            "symbols": ["H", "H"],
            "pos": [[5e-9, -5e-9, -0.0], [1.234567895, -1e-10, 0]],
            "arrays": {"forces_vac": np.zeros((2, 3))},
            "info": {"frame_id": "d1", "source_id": "run1", "window_id": 0, "phase": "gas",
                     "rc": 0, "level": "synthetic", "energy_vac": -1.25},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "b2.extxyz"
            write_extxyz(path, [frame])
            original = read_extxyz(path)[0]
            row, = evaluate(path, LennardJones())
        self.assertEqual(row["reference_energy_eV"], -1.25)
        self.assertEqual(row["snapshot_sha256"], snapshot_digest([1, 1], original["pos"]))

        atoms = Atoms("H2")
        atoms.info.update(frame_id="d1", energy_vac=-1.25, REF_energy=-1.25)
        atoms.new_array("forces_vac", np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, "must occur together"):
            vacuum_reference(atoms)
        atoms.new_array("REF_forces", np.zeros((2, 3)))
        self.assertEqual(vacuum_reference(atoms)[0], -1.25)
        atoms.arrays["forces_vac"][1, 1] = 0.01
        with self.assertRaisesRegex(ValueError, "conflicting"):
            vacuum_reference(atoms)
        atoms.arrays["forces_vac"][1, 1] = 0
        atoms.info["energy_vac"] = -1.5
        with self.assertRaisesRegex(ValueError, "conflicting"):
            vacuum_reference(atoms)


class VacuumMetricsTest(unittest.TestCase):
    def test_signed_energy_and_pooled_force_components(self):
        first = frame_errors(-10.0, -8.0, [[1, 0, -2]], [[4, 0, -2]])
        second = frame_errors(-4.0, -5.0, [[0, 0, 0]] * 2, [[0, 0, 0]] * 2)
        first.update(source_id="a", window_id="w1", rc_A=-1.0)
        second.update(source_id="b", window_id="w2", rc_A=0.5)
        self.assertEqual(first["energy_error_eV"], 2.0)
        self.assertEqual(second["energy_error_eV"], -1.0)
        result = summarize([first, second])
        self.assertEqual(result["n_force_components"], 9)
        self.assertEqual(result["energy_mae_eV"], 1.5)
        self.assertAlmostEqual(result["energy_rmse_eV"], math.sqrt(2.5))
        self.assertAlmostEqual(result["force_component_mae_eV_per_A"], 1 / 3)
        self.assertAlmostEqual(result["force_component_rmse_eV_per_A"], 1.0)
        self.assertEqual((result["rc_min_A"], result["rc_max_A"]), (-1.0, 0.5))

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            frame_errors(0, 0, [[0, 0, 0]], [[0, 0, 0]] * 2)
        with self.assertRaises(ValueError):
            frame_errors(0, 0, [[float("nan"), 0, 0]], [[0, 0, 0]])
        with self.assertRaises(ValueError):
            summarize([])


if __name__ == "__main__":
    unittest.main()
