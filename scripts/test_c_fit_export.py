"""Exercise the in-process save/export hook on CPU without training or reading a native model."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class ExportHookTest(unittest.TestCase):
    def test_numeric_round_trip_without_reopening_native(self):
        import numpy as np
        import torch
        from ase import Atoms
        from mace.calculators import MACECalculator
        from mace.cli import run_train
        import c_fit_export
        import c_mace_weights

        model = c_mace_weights.load_model(Path(__file__).resolve().parents[1] / "models/stage-c-gas-v1/weights.json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation = root / "synthetic-validation"
            validation.write_bytes(b"fixture")
            native = root / "fixture.model"
            output = root / "portable"

            def save_selected():
                torch.save(model, root / "irrelevant.model")
                torch.save(model, native)

            def compare(reference, restored, descriptor, path):
                self.assertIs(reference, model)
                self.assertEqual(path, validation)
                predictions = []
                for current in (reference, restored):
                    atoms = Atoms("HCO", positions=[[0, 0, 0], [1.1, 0.1, 0], [2.25, 0, -0.1]])
                    atoms.calc = MACECalculator(models=[current], device="cpu", default_dtype="float32")
                    predictions.append((atoms.get_potential_energy(), atoms.get_forces()))
                self.assertAlmostEqual(predictions[0][0], predictions[1][0], delta=5e-4)
                np.testing.assert_allclose(predictions[0][1], predictions[1][1], rtol=0, atol=1e-5)
                self.assertEqual(json.loads(descriptor.read_bytes())["source_model_sha256"],
                                 hashlib.sha256(native.read_bytes()).hexdigest())

            valid_sha = hashlib.sha256(validation.read_bytes()).hexdigest()
            with patch.object(c_fit_export, "VALID_SHA256", valid_sha), patch.object(run_train, "main", save_selected), \
                    patch.object(c_fit_export, "compare", compare), patch.object(torch, "load", side_effect=AssertionError("native reopen")):
                c_fit_export.train_and_export([], native_path=native, output_dir=output, validation=validation)
            self.assertEqual(json.loads((output / "in_memory_export.json").read_bytes())["status"], "CPU parity passed")
            with self.assertRaisesRegex(ValueError, "unsupported model descriptor"):
                c_mace_weights.verify_descriptor(output / "weights.json")
            descriptor = output / "weights.json"
            frozen_sha = hashlib.sha256(descriptor.read_bytes()).hexdigest()
            source_sha = hashlib.sha256(native.read_bytes()).hexdigest()
            with patch.object(c_mace_weights, "V2_NATIVE_SHA256", source_sha), \
                    patch.object(c_mace_weights, "V2_DESCRIPTOR_SHA256", frozen_sha):
                self.assertEqual(c_mace_weights.verify_descriptor(descriptor)["source_model_sha256"], source_sha)
                descriptor.write_bytes(descriptor.read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "frozen v2 descriptor"):
                    c_mace_weights.verify_descriptor(descriptor)


if __name__ == "__main__":
    unittest.main()
