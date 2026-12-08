"""Check Stage C vacuum metrics and snapshot IDs without loading a MACE model."""

import csv
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import c_mace_eval
from c_mace_eval import evaluate, frame_errors, summarize, vacuum_reference


class PinnedModelTest(unittest.TestCase):
    def test_portable_pair_stays_at_one_commit_and_bypasses_native_model_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            stage = root / "stage"
            stage.mkdir()

            def git(*args):
                return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

            git("init", "-q")
            model = repo / "models" / "gas"
            model.mkdir(parents=True)
            name = "models/gas/weights.json"
            archive = "models/gas/state_dict.npz"
            descriptor_bytes, tensor_bytes = b'{"fixture":1}', b"synthetic tensor archive"
            (repo / name).write_bytes(descriptor_bytes)
            (repo / archive).write_bytes(tensor_bytes)
            (model / "legacy.model").write_bytes(b"native fixture")
            git("add", "models")
            git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "first")
            first = git("rev-parse", "HEAD")
            git("update-ref", "refs/remotes/origin/main", first)
            (repo / name).write_bytes(b'{"fixture":2}')
            (repo / archive).write_bytes(b"changed working-tree archive")
            git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qam", "second")
            second = git("rev-parse", "HEAD")

            copy_blob = c_mace_eval.copy_model_blob

            def advance_main(commit, path, target):
                result = copy_blob(commit, path, target)
                if path.name == "weights.json":
                    git("update-ref", "refs/remotes/origin/main", second)
                return result

            portable_loader = Mock()
            modules = {"c_mace_weights": portable_loader, "mace.calculators": None}
            with patch.object(c_mace_eval, "REPO", repo), patch.dict(sys.modules, modules), \
                    patch.object(c_mace_eval, "copy_model_blob", side_effect=advance_main):
                calc, meta = c_mace_eval.load_main_calculator(name, stage, "cpu")
            self.assertIs(calc, portable_loader.load_calculator.return_value)
            portable_loader.load_calculator.assert_called_once_with(stage / "weights.json", device="cpu", dtype="float32")
            self.assertEqual((stage / "weights.json").read_bytes(), descriptor_bytes)
            self.assertEqual((stage / "state_dict.npz").read_bytes(), tensor_bytes)
            self.assertEqual(meta, {
                "path": name, "git_commit": first, "git_blob": git("rev-parse", f"{first}:{name}"),
                "descriptor_sha256": hashlib.sha256(descriptor_bytes).hexdigest(),
                "mace_model_sha256": hashlib.sha256(descriptor_bytes).hexdigest(),
                "state_dict_path": archive, "state_dict_git_blob": git("rev-parse", f"{first}:{archive}"),
                "state_dict_sha256": hashlib.sha256(tensor_bytes).hexdigest(),
            })

            native = Mock()
            legacy = "models/gas/legacy.model"
            with patch.object(c_mace_eval, "REPO", repo), \
                    patch.dict(sys.modules, {"mace.calculators": native, "c_mace_weights": None}):
                _, meta = c_mace_eval.load_main_calculator(legacy, stage, "cpu")
            native.MACECalculator.assert_called_once_with(model_paths=[str(stage / "legacy.model")], device="cpu")
            self.assertEqual(meta, {"path": legacy, "git_commit": second,
                                    "mace_model_sha256": hashlib.sha256(b"native fixture").hexdigest(),
                                    "git_blob": git("rev-parse", f"{second}:{legacy}")})

    def test_untracked_paths_are_rejected(self):
        for invalid in ("other/weights.json", "models/../weights.json", "models/other.json", "models/state_dict.npz"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "under models"):
                c_mace_eval.copy_main_model(invalid, Path("unused"))

    def test_cli_appends_exact_identity_to_every_frame(self):
        from ase import Atoms
        from ase.calculators.lj import LennardJones
        from ase.io import write

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            frames = []
            for number in range(2):
                atoms = Atoms("H2", positions=[[0, 0, 0], [1.2 + 0.1 * number, 0, 0]])
                atoms.info.update(frame_id=f"example-{number}", source_id="example", phase="gas",
                                  window_id=0, level="test", rc=0.0, REF_energy=0.0)
                atoms.arrays["REF_forces"] = np.zeros((2, 3))
                frames.append(atoms)
            labels = folder / "labels.extxyz"
            write(labels, frames, format="extxyz")
            for name in ("models/gas/weights.json", "models/gas.model"):
                model_hash = hashlib.sha256(name.encode()).hexdigest()
                args = ["c_mace_eval", "--test", str(labels), "--model", name, "--out", str(folder)]
                with patch.object(sys, "argv", args), patch.object(c_mace_eval, "load_main_calculator",
                        return_value=(LennardJones(), {"mace_model_sha256": model_hash})):
                    c_mace_eval.main()
                with (folder / "mace_frames.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([r["mace_model_sha256"] for r in rows], [model_hash, model_hash])
                self.assertEqual(json.loads((folder / "mace_metrics.json").read_bytes())["model"]["mace_model_sha256"], model_hash)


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
