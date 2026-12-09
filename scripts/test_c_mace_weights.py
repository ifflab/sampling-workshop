"""Targeted tests for the published gas-v1 numeric model and its loader."""
import hashlib
import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from c_mace_weights import load_calculator, load_model, verify_descriptor

PACKAGE = Path(__file__).resolve().parents[1] / "models" / "stage-c-gas-v1"
PACKAGE_V3 = Path(__file__).resolve().parents[1] / "models" / "stage-c-gas-v3"
HAS_MACE = all(find_spec(pkg) is not None for pkg in ("mace", "torch", "e3nn", "ase"))


class TestGasWeights(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.descriptor = Path(self.tmp.name) / "weights.json"
        self.archive = self.descriptor.with_name("state_dict.npz")
        shutil.copyfile(PACKAGE / "weights.json", self.descriptor)
        shutil.copyfile(PACKAGE / "state_dict.npz", self.archive)
        self.d = json.loads(self.descriptor.read_bytes())

    def write_descriptor(self):
        self.descriptor.write_text(json.dumps(self.d), encoding="utf-8")

    def test_hash_path_and_architecture(self):
        self.assertEqual(verify_descriptor(self.descriptor), self.d)
        self.d["weights"]["file"] = "../state_dict.npz"
        self.write_descriptor()
        with self.assertRaisesRegex(ValueError, "weights descriptor"):
            verify_descriptor(self.descriptor)
        self.d["weights"]["file"] = "state_dict.npz"
        self.d["architecture"]["interaction_cls"] = "some.external.class"
        self.write_descriptor()
        with self.assertRaisesRegex(ValueError, "unsupported gas-v1 architecture"):
            verify_descriptor(self.descriptor)
        shutil.copyfile(PACKAGE / "weights.json", self.descriptor)
        self.archive.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_descriptor(self.descriptor)

    @unittest.skipUnless(HAS_MACE, "requires the Stage C MACE environment")
    def test_bad_state_even_with_matching_hash(self):
        with np.load(self.archive, allow_pickle=False) as archive:
            original = {name: archive[name] for name in archive.files}
        for key, replacement, message in (
                ("r_max", np.array(4, dtype=np.float32), "contradicts descriptor"),
                ("r_max", np.array(5, dtype=np.float64), "shape or dtype"),
                ("r_max", np.array([5], dtype=np.float32), "shape or dtype"),
                ("r_max", np.array(float("nan"), dtype=np.float32), "non-finite"),
                ("extra", np.array(0), "archive entries")):
            with self.subTest(message=message, replacement=replacement):
                changed = dict(original)
                changed[key] = replacement
                np.savez(self.archive, **changed)
                self.d["weights"]["sha256"] = hashlib.sha256(self.archive.read_bytes()).hexdigest()
                self.write_descriptor()
                with self.assertRaisesRegex(ValueError, message):
                    load_model(self.descriptor)

    @unittest.skipUnless(HAS_MACE, "requires the Stage C MACE environment")
    def test_no_model_deserialization_and_force_evaluation(self):
        import torch
        from ase import Atoms
        # Initialize the trusted dependency stack first; e3nn 0.4.4 imports its own packaged constants.
        from mace.calculators import MACECalculator

        with patch.object(torch, "load", side_effect=AssertionError("unexpected torch.load")), \
                patch.object(torch.jit, "load", side_effect=AssertionError("unexpected torch.jit.load")):
            calc = load_calculator(self.descriptor, device="cpu", dtype="float32")
            self.assertIsInstance(calc, MACECalculator)
            atoms = Atoms("HCO", positions=[[0., 0., 0.], [1., 0., 0.], [2.2, .2, 0.]], calculator=calc)
            self.assertTrue(np.isfinite(atoms.get_potential_energy()))
            self.assertEqual(atoms.get_forces().shape, (3, 3))
            self.assertTrue(np.isfinite(atoms.get_forces()).all())

    def test_v3_descriptor_and_zbl_rejection(self):
        v3_desc = PACKAGE_V3 / "weights.json"
        if not v3_desc.is_file():
            self.skipTest("stage-c-gas-v3 package not present")
        d = verify_descriptor(v3_desc)
        self.assertEqual(d["format"], "stage-c-gas-v3-mace-npz-v1")
        self.assertIs(d["architecture"]["pair_repulsion"], True)
        # v1 must still reject pair_repulsion=True
        self.d["architecture"]["pair_repulsion"] = True
        self.write_descriptor()
        with self.assertRaisesRegex(ValueError, "unsupported gas-v1 architecture"):
            verify_descriptor(self.descriptor)

    @unittest.skipUnless(HAS_MACE, "requires the Stage C MACE environment")
    def test_v3_zbl_load_and_force_evaluation(self):
        import torch
        from ase import Atoms
        from mace.calculators import MACECalculator

        v3_desc = PACKAGE_V3 / "weights.json"
        if not v3_desc.is_file():
            self.skipTest("stage-c-gas-v3 package not present")
        with patch.object(torch, "load", side_effect=AssertionError("unexpected torch.load")), \
                patch.object(torch.jit, "load", side_effect=AssertionError("unexpected torch.jit.load")):
            calc = load_calculator(v3_desc, device="cpu", dtype="float32")
            self.assertIsInstance(calc, MACECalculator)
            atoms = Atoms("HCO", positions=[[0., 0., 0.], [1., 0., 0.], [2.2, .2, 0.]], calculator=calc)
            e_eq = atoms.get_potential_energy()
            self.assertTrue(np.isfinite(e_eq))
            self.assertEqual(atoms.get_forces().shape, (3, 3))
            self.assertTrue(np.isfinite(atoms.get_forces()).all())
            # Short-range ZBL repulsion must raise energy sharply when two atoms approach 0.3 A
            atoms_close = Atoms("HCO", positions=[[0., 0., 0.], [0.3, 0., 0.], [2.2, .2, 0.]], calculator=calc)
            self.assertGreater(atoms_close.get_potential_energy(), e_eq + 10.0)


if __name__ == "__main__":
    unittest.main()
