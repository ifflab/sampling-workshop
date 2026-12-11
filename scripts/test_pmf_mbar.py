#!/usr/bin/env python3
"""Tests for pmf_mbar.py (#157): exact sampling from known surfaces, no MD needed.

Run from scripts/:  python -m unittest test_pmf_mbar
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import pmf
import pmf_mbar

KT = pmf.KB * 300.0


def sample_1d(F, grid, centre, kappa, n, rng):
    """Exact samples of exp(-(F + 0.5*kappa*(x-c)^2)/kT) on a fine grid (inverse CDF)."""
    logp = -(F(grid) + 0.5 * kappa * (grid - centre) ** 2) / KT
    p = np.exp(logp - logp.max())
    cdf = np.cumsum(p)
    cdf /= cdf[-1]
    return np.interp(rng.random(n), cdf, grid)


def sample_2d(F2, xg, pg, centre, kappa, pc, kphi, pref, n, rng):
    """Exact samples of a biased 2D density on a grid (cell centre + uniform jitter)."""
    X, P = np.meshgrid(xg, pg, indexing="ij")
    u = F2(X, P) + 0.5 * kappa * (X - centre) ** 2
    if np.isfinite(pc):
        u = u + pref * kphi * pmf_mbar.periodic_dphi(P, pc) ** 2
    w = np.exp(-(u - u.min()) / KT).ravel()
    w /= w.sum()
    k = rng.choice(w.size, size=n, p=w)
    i, j = np.unravel_index(k, X.shape)
    dx, dp = xg[1] - xg[0], pg[1] - pg[0]
    return xg[i] + (rng.random(n) - 0.5) * dx, pmf_mbar.periodic_dphi(pg[j] + (rng.random(n) - 0.5) * dp, 0.0)


def double_well(x):
    return 2.0 * (x ** 2 - 1.0) ** 2   # kcal/mol, minima at +-1, barrier 2 at 0


class PeriodicDifference(unittest.TestCase):
    def test_wraps_across_180(self):
        self.assertAlmostEqual(float(pmf_mbar.periodic_dphi(179.0, -179.0)), -2.0)
        self.assertAlmostEqual(float(pmf_mbar.periodic_dphi(-179.0, 179.0)), 2.0)
        self.assertAlmostEqual(float(pmf_mbar.periodic_dphi(10.0, 350.0)), 20.0)

    def test_load_states_multi_dataset_window_offset(self):
        d1 = {"rc": np.zeros(4), "phi": np.zeros(4), "window": [0, 0, 1, 1], "centers": [-1.0, 0.0], "kappas": 40.0}
        d2 = {"rc": np.zeros(2), "phi": np.full(2, 40.0), "window": [0, 0], "centers": [-0.8], "kappas": 40.0,
              "phi_centers": [40.0], "k_phi": [0.003]}
        s = pmf_mbar.load_states([d1, d2])
        np.testing.assert_array_equal(s["state"], [0, 0, 1, 1, 2, 2])
        self.assertEqual(len(s["c"]), 3)


class OneDimensional(unittest.TestCase):
    """With 1D windows only, MBAR must reproduce WHAM (pmf.py) and the true profile."""

    def setUp(self):
        rng = np.random.default_rng(1)
        grid = np.linspace(-2.0, 2.0, 40001)
        self.centers = np.linspace(-1.6, 1.6, 17)
        self.kappa = 40.0
        rc, win = [], []
        for i, c in enumerate(self.centers):
            x = sample_1d(double_well, grid, c, self.kappa, 2000, rng)
            rc.append(x)
            win.append(np.full(len(x), i))
        self.rc, self.win = np.concatenate(rc), np.concatenate(win)
        self.data = {"rc": self.rc, "phi": np.zeros_like(self.rc), "window": self.win,
                     "centers": self.centers, "kappas": self.kappa}
        self.edges = pmf.make_edges(-1.5, 1.5, 30)

    def test_matches_wham_and_truth(self):
        s = pmf_mbar.load_states([self.data])
        res = pmf_mbar.solve(s, KT, 1.0, self.edges, (-0.5, 0.5))
        xw, Fw, _ = pmf.wham(self.rc, self.win, self.centers, self.kappa, KT, self.edges)
        both = np.isfinite(res["F"]) & np.isfinite(Fw)
        # #157 acceptance: reproduce pmf.py on 1D-only data within 0.1 kcal/mol.
        self.assertLess(np.max(np.abs((res["F"] - Fw)[both] - np.mean((res["F"] - Fw)[both]))), 0.1)
        self.assertAlmostEqual(res["barrier"], 2.0, delta=0.15)

    def test_log_weight_reweights_to_a_new_hamiltonian(self):
        # Adding dE = 1.5*x (kcal/mol) as -beta*dE must give the profile of double_well + 1.5*x.
        d = dict(self.data, log_weight=-1.5 * self.rc / KT)
        s = pmf_mbar.load_states([d])
        res = pmf_mbar.solve(s, KT, 1.0, self.edges, (-0.5, 0.5))
        x = res["x"]
        truth = double_well(x) + 1.5 * x
        fin = np.isfinite(res["F"])
        diff = res["F"][fin] - truth[fin]
        self.assertLess(np.max(np.abs(diff - diff.mean())), 0.15)


class TwoDimensional(unittest.TestCase):
    """Two phi basins (P near 0, G near +-70) separated by a phi barrier; their balance shifts with rc."""

    @staticmethod
    def F2(x, phi):
        a = np.radians(np.abs(phi))
        basin = 3.0 * (1 - np.cos(3 * a)) / 2.0          # minima at 0 and 120 -> P and G-like, barrier 3 at 60
        tilt = 1.2 * x * np.cos(a)                       # P favoured at low x, G at high x
        return double_well(x) + basin + tilt

    def marginal(self, x):
        pg = np.linspace(-180, 180, 3601)[:-1]
        X, P = np.meshgrid(x, pg, indexing="ij")
        F = -KT * np.log(np.exp(-self.F2(X, P) / KT).sum(axis=1))
        return F - F.min()

    def build(self, phi_centres, kphi, pref, signs=(+1,), seed=2, n=600):
        rng = np.random.default_rng(seed)
        xg = np.linspace(-2.0, 2.0, 401)
        pg = np.linspace(-180.0, 180.0, 361)[:-1]
        centers = np.linspace(-1.5, 1.5, 7)
        rc, phi, win, c, pc = [], [], [], [], []
        for cx in centers:
            for p0 in [np.nan] + [s * p for p in phi_centres for s in signs]:
                x, ph = sample_2d(self.F2, xg, pg, cx, 40.0, p0, kphi, pref, n, rng)
                rc.append(x); phi.append(ph); win.append(np.full(n, len(c)))
                c.append(cx); pc.append(p0)
        return {"rc": np.concatenate(rc), "phi": np.concatenate(phi), "window": np.concatenate(win),
                "centers": np.array(c), "kappas": 40.0, "phi_centers": np.array(pc), "k_phi": kphi}

    def check(self, data, pref, mirror):
        s = pmf_mbar.load_states([data])
        if mirror:
            s = pmf_mbar.mirror(s)
        edges = pmf.make_edges(-1.4, 1.4, 28)
        res = pmf_mbar.solve(s, KT, pref, edges, (-0.5, 0.5))
        truth = self.marginal(res["x"])
        fin = np.isfinite(res["F"])
        diff = res["F"][fin] - truth[fin]
        return np.max(np.abs(diff - diff.mean())), s, res

    def test_recovers_marginal_with_both_phi_signs(self):
        data = self.build([0, 30, 60, 90, 120], 0.0015, 1.0, signs=(+1, -1))
        err, _, _ = self.check(data, 1.0, mirror=False)
        self.assertLess(err, 0.2)

    def test_mirror_replaces_negative_windows(self):
        # Only +phi windows were run; the mirror must recover the symmetric marginal.
        data = self.build([0, 30, 60, 90, 120], 0.0015, 1.0, signs=(+1,))
        err, s, _ = self.check(data, 1.0, mirror=True)
        self.assertLess(err, 0.2)
        n2d_pos = int(np.sum(np.isfinite(data["phi_centers"]) & (data["phi_centers"] > 0)))
        self.assertEqual(len(s["c"]), len(data["centers"]) + n2d_pos)   # one new state per p != 0

    def test_half_form_is_respected(self):
        data = self.build([0, 30, 60, 90, 120], 0.003, 0.5, signs=(+1,))
        err_ok, _, _ = self.check(data, 0.5, mirror=True)
        err_wrong, _, _ = self.check(data, 1.0, mirror=True)
        self.assertLess(err_ok, 0.2)
        self.assertGreater(err_wrong, err_ok)

    def test_overlap_rows_sum_to_one_and_stiff_restraint_is_flagged(self):
        soft = self.build([0, 20, 40, 60, 80], 0.003, 1.0, n=300)
        stiff = self.build([0, 20, 40, 60, 80], 0.02, 1.0, n=300)
        worst = []
        for data in (soft, stiff):
            s = pmf_mbar.mirror(pmf_mbar.load_states([data]))
            res = pmf_mbar.solve(s, KT, 1.0, pmf.make_edges(-1.4, 1.4, 28), (-0.5, 0.5))
            O = pmf_mbar.overlap_matrix(res["u"], s["state"], res["f"])
            np.testing.assert_allclose(O.sum(axis=1), 1.0, atol=1e-8)
            worst.append(min(pmf_mbar.phi_neighbour_overlap(O, s).values()))
        self.assertGreater(worst[0], 0.03)     # sigma ~10 deg at 20 deg spacing overlaps
        self.assertLess(worst[1], worst[0])    # sigma ~4 deg (#157 as proposed) overlaps much less


    def test_duplicate_phi_centres_use_worst_pair_between_adjacent_groups(self):
        states = {"c": np.full(4, -0.8), "p": np.array([0.0, 20.0, 0.0, 20.0])}
        overlap = np.ones((4, 4))
        overlap[0, 1] = overlap[1, 0] = 0.20
        overlap[0, 3] = overlap[3, 0] = 0.10
        overlap[2, 1] = overlap[1, 2] = 0.08
        overlap[2, 3] = overlap[3, 2] = 0.01

        result = pmf_mbar.phi_neighbour_overlap(overlap, states)

        self.assertEqual(set(result), {(-0.8, 0.0, 20.0)})
        self.assertAlmostEqual(result[(-0.8, 0.0, 20.0)], 0.01)

class Bootstrap(unittest.TestCase):
    def test_mirrored_copies_follow_their_originals(self):
        n = 50
        s = pmf_mbar.load_states([{"rc": np.linspace(-1, 1, n), "phi": np.linspace(0, 90, n),
                                   "window": np.repeat([0, 1], n // 2), "centers": [-0.5, 0.5], "kappas": 40.0,
                                   "phi_centers": [np.nan, 60.0], "k_phi": 0.003}])
        m = pmf_mbar.mirror(s)
        ix = pmf_mbar.block_bootstrap_indices(m, 5, np.random.default_rng(0))
        half = len(ix) // 2
        np.testing.assert_array_equal(m["origin"][ix[:half]], m["origin"][ix[half:]])
        self.assertTrue(np.all(~m["mirrored"][ix[:half]]) and np.all(m["mirrored"][ix[half:]]))


class CommandLine(unittest.TestCase):
    def test_runs_end_to_end(self):
        rng = np.random.default_rng(3)
        grid = np.linspace(-2, 2, 4001)
        centers = np.linspace(-1.6, 1.6, 9)
        rc = np.concatenate([sample_1d(double_well, grid, c, 40.0, 500, rng) for c in centers])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.npz"
            np.savez(path, rc=rc, phi=np.zeros_like(rc), window=np.repeat(np.arange(9), 500),
                     centers=centers, kappas=40.0, temperature=300.0)
            out = io.StringIO()
            with redirect_stdout(out):
                rcode = pmf_mbar.main([str(path), "--phi-form", "full", "--bootstrap", "5",
                                       "--ts-window", "-0.5", "0.5", "--map", str(Path(tmp) / "m.npz")])
            self.assertEqual(rcode, 0)
            self.assertIn("# barrier =", out.getvalue())
            self.assertTrue((Path(tmp) / "m.npz").exists())


if __name__ == "__main__":
    unittest.main()
