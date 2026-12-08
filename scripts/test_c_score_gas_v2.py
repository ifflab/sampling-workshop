"""Arithmetic and split/geometry contracts for the v2 gate, on synthetic parents only."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.data import atomic_masses

from c_prepare import write_split
from c_score_gas_v2 import (FRAGMENT_B, METHODS, NUMBERS, displacement_tangent, endpoint_rise,
                            score_family, stretch_errors, stretch_report)
from make_stage_e_input import snapshot_digest


def geometry(distance, offset=0.0):
    pos = np.zeros((14, 3))
    pos[FRAGMENT_B, 0] = distance
    pos[:, 2] = offset
    return Atoms(numbers=NUMBERS, positions=pos)


class Linear(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, slope):
        super().__init__()
        self.slope = slope

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        # Energy potential k*(x_4-x_3). Gradient gives an analytic reference projection.
        forces = np.zeros((14, 3))
        forces[2, 0] = self.slope
        forces[3, 0] = -self.slope
        self.results = {"energy": (atoms.positions[3, 0] - atoms.positions[2, 0])*self.slope, "forces": forces}


class TestStretch(unittest.TestCase):
    def test_actual_displacement_and_rotation(self):
        p = geometry(2.5).positions
        q = geometry(3.0).positions
        q[FRAGMENT_B[-1], 1] += 0.2
        masses = atomic_masses[NUMBERS]
        tangent, length = displacement_tangent(p, q, masses)
        np.testing.assert_allclose(tangent * length, q-p)
        rotate = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        rotated, distance = displacement_tangent(p @ rotate + 2, q @ rotate + 2, masses)
        self.assertAlmostEqual(length, distance)
        np.testing.assert_allclose(rotated, tangent @ rotate, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            displacement_tangent(p, p+1, masses)

    def test_family_rise_and_projection(self):
        points = []
        for t in (2.5, 2.75, 3.0):
            atoms = geometry(t)
            forces, energies = {}, {}
            for method, slope in zip(METHODS, (2, -1, 1.9)):
                atoms.calc = Linear(slope)
                forces[method] = atoms.get_forces()
                energies[method] = atoms.get_potential_energy()
            points.append({"frame_id": str(t), "source_id": "scan", "parent_frame_id": "p",
                           "parent_source_id": "w", "split": "test", "snapshot_sha256": "test",
                           "positions": atoms.positions, "target": t, "shorter": t, "energies": energies, "forces": forces})
        c, s, sign = score_family(points[::-1], atomic_masses[NUMBERS], {"v1": "1", "v2": "2"})
        self.assertTrue(sign["v2_correct_sign"])
        self.assertEqual(sign["delta_E_eV"]["ORCA"], 1)
        self.assertEqual(len(s), 8)
        np.testing.assert_allclose([r["ORCA_projected_force_eV_per_A"] for r in s], -2, rtol=0, atol=1e-12)
        metrics = stretch_errors(c, s)
        self.assertEqual(metrics["v1"]["energy_differences"], 2)
        self.assertAlmostEqual(metrics["v2"]["projected_force_RMSE_eV_per_A"], 0.1)
        self.assertIsNone(endpoint_rise(points[1:])["v2_correct_sign"])
        points[-1]["energies"]["v2"] = 0
        self.assertFalse(endpoint_rise(points)["v2_correct_sign"])
        points[-1]["energies"]["ORCA"] = points[0]["energies"]["ORCA"] + 0.02
        self.assertIsNone(endpoint_rise(points)["v2_correct_sign"])

    def test_primary_grid_excludes_shortest_points_and_incomplete_grid(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ledger = []
            for split, sources in (("valid", ["w26"]), ("test", ["w20", "w23"])):
                frames = []
                for source in sources:
                    ledger.append({"origin": "v1", "source_id": source, "split": split})
                    for t in (2.3, 2.5, 2.75, 3.0, 3.25):
                        frame = geometry(t, offset=int(source[1:])/100)
                        frame.calc = Linear(2)
                        frame.info.update(frame_id=f"{source}-{t}", source_id=source, window_id=-1,
                                          phase="gas", level="reference", rc=0, REF_energy=frame.get_potential_energy())
                        frame.set_array("REF_forces", frame.get_forces())
                        frame.calc = None
                        row = dict(frame_id=frame.info["frame_id"], source_id=source, parent_frame_id=source + "-parent",
                                   parent_source_id=source, split=split, snapshot_sha256=snapshot_digest(frame.numbers, frame.positions),
                                   origin="augmentation", min_reactive_bond_A=t, target_min_reactive_bond_A=t,
                                   presentations=1, reason="eligible")
                        # Deliberately remove a primary held-out point; other ranges still score.
                        if source == "w23" and t == 2.75:
                            row.update(presentations=0, reason="state uncertain")
                        else:
                            frames.append(frame)
                        ledger.append(row)
                write_split(root / f"{split}.extxyz", frames)
            with (root / "split_manifest.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(ledger[-1]))
                writer.writeheader()
                writer.writerows(ledger)
            result = stretch_report(root, {"v1": Linear(-1), "v2": Linear(1.9)}, {"v1": "a", "v2": "b"}, root)
            self.assertEqual(result["test"]["RKS_numerical_gate"], "inconclusive")
            self.assertEqual(result["test"]["parents_missing_primary_targets"], ["w23-parent"])
            self.assertEqual(result["test"]["metrics"]["v2"]["frames"], 5)
            self.assertEqual(result["test"]["excluded_reasons"], {"state uncertain": 1})
            with (root / "stretch_curves.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(set(r["target_min_reactive_bond_A"] for r in rows), {"2.5", "2.75", "3.0"})
            self.assertTrue(all(r["anchor_frame_id"].endswith("-2.5") for r in rows))
            with (root / "full_stretch_curves.csv").open() as f:
                self.assertTrue(all(r["anchor_frame_id"].endswith("-2.3") for r in csv.DictReader(f)))


if __name__ == "__main__":
    unittest.main()
