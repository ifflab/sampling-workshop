#!/usr/bin/env python3
"""Tests for scripts/mbar_inputs.py on a synthetic two-window run directory."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbar_inputs  # noqa: E402


def _xyz(phi_deg):
    t = np.radians(phi_deg + 45.0)  # same construction as test_d_openmm: phi(C1C2O3C4) = phi_deg
    p = [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [np.cos(t), np.sin(t), 1.5]]
    return "4\nx\n" + "".join(f"C {a:.10f} {b:.10f} {c:.10f}\n" for a, b, c in p)


def _window(root, wid, rc0, phi_r, nsteps=100, capture=50, part=1):
    w = os.path.join(root, "water", f"w{wid:02d}")
    os.makedirs(w, exist_ok=True)
    tag, start = f"{part:02d}", (part - 1) * nsteps
    meta = {"window_id": wid, "rc0_A": rc0, "k_amber": 50.0, "temperature_K": 300.0, "capture_stride": capture,
            "phi_restraint": None if phi_r is None else {"atoms_1based": [1, 2, 3, 4], "phi0_deg": phi_r, "k_kcal_per_deg2": 0.003}}
    json.dump(meta, open(os.path.join(w, "window_meta.json"), "w"))
    open(os.path.join(w, f"part{tag}_done.json"), "w").write("{}")
    steps = np.arange(nsteps + 1)
    np.savetxt(os.path.join(w, f"rc_prod_part{tag}.dat"), np.c_[steps, rc0 + 0.001 * (start + steps), np.zeros_like(steps)])
    if phi_r is not None:
        np.savetxt(os.path.join(w, f"phi_prod_part{tag}.dat"), np.c_[steps, phi_r + 0.1 * steps])
    else:
        for s in range(0, nsteps, capture):
            d = os.path.join(w, "snapshots", f"part{tag}", f"step_{start + s:06d}")  # global MD step, as d_openmm
            os.makedirs(d)
            open(os.path.join(d, "inpfile.xyz"), "w").write(_xyz(70.0 + start + s))


class TestMbarInputs(unittest.TestCase):
    def test_build_1d_and_2d(self):
        with tempfile.TemporaryDirectory() as tmp:
            r1, r2 = os.path.join(tmp, "oned"), os.path.join(tmp, "twod")
            _window(r1, 15, -1.0, None); _window(r1, 16, -0.9, None); _window(r2, 15, -1.0, 40.0)
            d = mbar_inputs.build([r1, r2], stride=50, exclude_1d={16})
            np.testing.assert_allclose(d["centers"], [-1.0, -1.0])
            np.testing.assert_allclose(d["kappas"], [100.0, 100.0])
            self.assertTrue(np.isnan(d["phi_centers"][0])); self.assertEqual(d["phi_centers"][1], 40.0)
            # steps 0 and 50 of each window (step 100 is the next part's start)
            np.testing.assert_allclose(d["rc"], [-1.0, -0.95, -1.0, -0.95])
            np.testing.assert_allclose(d["phi"], [70.0, 120.0, 40.0, 45.0], atol=1e-8)
            np.testing.assert_array_equal(d["window"], [0, 0, 1, 1])
            # second part of the 1D window: snapshots named from global step 100
            _window(r1, 15, -1.0, None, part=2)
            d = mbar_inputs.build([r1], stride=50, exclude_1d={16})
            np.testing.assert_allclose(d["phi"], [70.0, 120.0, 170.0, -140.0], atol=1e-8)
            np.testing.assert_allclose(d["rc"], [-1.0, -0.95, -0.9, -0.85])
            with self.assertRaises(ValueError):
                mbar_inputs.build([r1], stride=25)  # not a multiple of capture_stride for 1D


if __name__ == "__main__":
    unittest.main()
