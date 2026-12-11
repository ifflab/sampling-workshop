"""Tests for the #166 weighted DFT/MM label estimator."""
import unittest
import numpy as np
import estimators_mbar as em


class FrameAlignment(unittest.TestCase):
    def setUp(self):
        self.mbar = {
            "window": np.array([0, 0, 1, 1]),
            "time": np.array([10, 20, 10, 20]),
            "labels": np.array(["r0/w17", "r0/w18"]),
            "rc": np.array([-0.6, -0.5, -0.6, -0.5]),
            "phi": np.array([10.0, 20.0, 10.0, 20.0]),
        }

    def test_matches_full_window_part_and_step(self):
        labels = {"window": ["r0/w17", "r0/w17"], "part": [0, 0], "step": [20, 10],
                  "dE": [1.2, 0.4], "rc": [-0.5, -0.6], "phi": [20.0, 10.0]}
        ix, label_ix, unmatched = em.align_labels(self.mbar, labels)
        np.testing.assert_array_equal(ix, [1, 0])
        np.testing.assert_array_equal(label_ix, [0, 1])
        self.assertEqual(unmatched, 0)

    def test_skips_unmatched_final_part_step_and_reports_count(self):
        labels = {"window": ["r0/w17"] * 3, "part": [0, 0, 0],
                  "step": [20, 999, 10], "dE": [1.2, 9.9, 0.4]}
        ix, label_ix, unmatched = em.align_labels(self.mbar, labels, allow_unmatched=True)
        np.testing.assert_array_equal(ix, [1, 0])
        np.testing.assert_array_equal(label_ix, [0, 2])
        self.assertEqual(unmatched, 1)
        with self.assertRaisesRegex(ValueError, "1 labelled frames"):
            em.align_labels(self.mbar, labels)

    def test_rejects_unknown_and_duplicate_keys(self):
        unknown = {"window": ["r9/w17"], "time": [10], "dE": [0.2]}
        with self.assertRaisesRegex(ValueError, "do not match"):
            em.align_labels(self.mbar, unknown)
        duplicate = {"window": ["r0/w17", "r0/w17"], "time": [10, 10],
                     "dE": [0.2, 0.3]}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            em.align_labels(self.mbar, duplicate)

    def test_rejects_ambiguous_numeric_window_id(self):
        mbar = {
            "window": np.array([0, 1]),
            "time": np.array([10, 10]),
            "labels": np.array(["r0/w17", "r1/w17"]),
            "rc": np.array([-0.6, -0.6]),
            "phi": np.array([10.0, 10.0]),
        }
        labels = {"window_id": [17], "part": [0], "step": [10], "dE": [0.2]}
        with self.assertRaisesRegex(ValueError, "ambiguous.*complete window name"):
            em.align_labels(mbar, labels)

    def test_checks_optional_coordinates(self):
        labels = {"window": ["r0/w17"], "part": [0], "step": [10],
                  "dE": [0.2], "rc": [-0.1]}
        with self.assertRaisesRegex(ValueError, "label rc"):
            em.align_labels(self.mbar, labels)


class UnmatchedCountGuard(unittest.TestCase):
    def test_allows_one_unmatched_label_per_window_part(self):
        labels = {"window": ["r0/w17", "r0/w17", "r0/w18"],
                  "part": [0, 0, 1], "dE": [0.1, 0.2, 0.3]}
        em.validate_unmatched_count(labels, 2)
        with self.assertRaisesRegex(ValueError, "check that part/step"):
            em.validate_unmatched_count(labels, 3)

    def test_limits_unmatched_labels_to_five_percent_without_parts(self):
        labels = {"window": ["r0/w17"] * 20, "dE": np.zeros(20)}
        em.validate_unmatched_count(labels, 1)
        with self.assertRaisesRegex(ValueError, "exceeding the allowed"):
            em.validate_unmatched_count(labels, 2)


class CorrelationAndWeights(unittest.TestCase):
    def test_constant_series_has_unit_statistical_inefficiency(self):
        self.assertEqual(em.statistical_inefficiency(np.ones(25)), 1.0)
        self.assertEqual(em.statistical_inefficiency([1.0, 2.0]), 1.0)

    def test_correlated_series_has_greater_than_one(self):
        rng = np.random.default_rng(11)
        x = np.zeros(10000)
        noise = rng.normal(size=len(x))
        for i in range(1, len(x)):
            x[i] = 0.8 * x[i - 1] + noise[i]
        g = em.statistical_inefficiency(x)
        self.assertGreater(g, 3.0)
        self.assertLess(g, 15.0)

    def test_exp_and_mbar_weighted_average_and_ess(self):
        kT = 0.6
        e = np.array([0.0, 1.0])
        raw = em._one_estimate(e, np.zeros(2), np.ones(2), kT)
        weighted = em._one_estimate(e, np.log([9.0, 1.0]), np.ones(2), kT)
        self.assertAlmostEqual(raw[0], -kT * np.log((1 + np.exp(-1 / kT)) / 2))
        self.assertAlmostEqual(weighted[0], -kT * np.log((9 + np.exp(-1 / kT)) / 10))
        self.assertNotAlmostEqual(raw[0], weighted[0])
        self.assertAlmostEqual(raw[2], (1 + np.exp(-1 / kT)) ** 2 / (1 + np.exp(-2 / kT)))
        self.assertAlmostEqual(weighted[2], (9 + np.exp(-1 / kT)) ** 2 / (81 + np.exp(-2 / kT)))

    def test_per_bin_reports_ess_and_whole_window_bootstrap(self):
        rc = np.array([-0.65, -0.64, -0.63, -0.62, -0.55, -0.54, -0.53, -0.52])
        dE = np.array([0.0, 0.1, 0.2, 0.3, 0.8, 0.9, 1.0, 1.1])
        window = np.array(["a"] * 4 + ["b"] * 4)
        time = np.tile([1, 2, 3, 4], 2)
        rows, g = em.per_bin(rc, dE, np.zeros(8), window, time,
                             np.array([-0.7, -0.5]), 0.6, n_boot=30, seed=3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n"], 8)
        self.assertLessEqual(rows[0]["raw_ess"], 8)
        self.assertLessEqual(rows[0]["mbar_ess"], 8)
        self.assertEqual(rows[0]["bootstrap_valid"], 30)
        self.assertEqual(set(g), {"a", "b"})


if __name__ == "__main__":
    unittest.main()
