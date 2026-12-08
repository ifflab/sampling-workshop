"""Check Stage C metric arithmetic without loading a model or requiring ASE/MACE."""

import math
import unittest

from c_mace_eval import frame_errors, summarize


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
