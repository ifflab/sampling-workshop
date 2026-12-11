import unittest
import tempfile
from pathlib import Path
import numpy as np
from scipy.special import erf

import pmf
from basin_reference import basin_free_energy, reference_metrics, HistogramWham, read_profile_text


class BasinTests(unittest.TestCase):
    def test_flat_density_and_reference_length(self):
        edges = np.array([-4.5, -4, -3, -1.5, -1., 0., 1.])
        F = np.zeros(6)
        kT = .6
        self.assertAlmostEqual(basin_free_energy(edges, F, (-4.3, -1.5), kT), -kT*np.log(2.8))
        self.assertAlmostEqual(basin_free_energy(edges, F, (-4.3, -1.5), kT, 2), -kT*np.log(1.4))

    def test_energy_shift_cancels(self):
        e = np.linspace(-5, 1, 61)
        f = ((e[:-1]+e[1:])/2 + 3)**2
        a = reference_metrics(e, f)
        b = reference_metrics(e, f+827)
        np.testing.assert_allclose(a[[0,1,2,4,5]], b[[0,1,2,4,5]], atol=2e-12)

    def test_gaussian_quadrature(self):
        e = np.linspace(-5, 1, 12001)
        x = (e[:-1]+e[1:])/2
        sigma, mu, kT = .35, -3., .6
        f = kT*(x-mu)**2/(2*sigma**2)
        lo, hi = -4.3, -1.5
        exact = sigma*np.sqrt(np.pi/2)*(erf((hi-mu)/(np.sqrt(2)*sigma))-erf((lo-mu)/(np.sqrt(2)*sigma)))
        self.assertAlmostEqual(basin_free_energy(e, f, (lo,hi), kT), -kT*np.log(exact), places=8)

    def test_missing_basin_or_path_rejected(self):
        e = np.linspace(-5,1,61)
        for idx in (10, 39):
            f = np.zeros(60); f[idx] = np.inf
            with self.assertRaises(ValueError):
                reference_metrics(e,f)
        with self.assertRaises(ValueError):
            basin_free_energy(e, np.zeros(60), (-6,-2), .6)

    def test_histogram_refinement_and_coordinate_units(self):
        e = np.linspace(-5,1,61); f = np.sin(e[:-1])
        refined = np.sort(np.r_[e, (e[:-1]+e[1:])/2])
        a = basin_free_energy(e,f,(-4.3,-1.5),.6)
        self.assertAlmostEqual(a, basin_free_energy(refined,np.repeat(f,2),(-4.3,-1.5),.6))
        self.assertAlmostEqual(a, basin_free_energy(e/10,f,(-.43,-.15),.6,.1))

    def test_newton_matches_main_weighted_and_unweighted(self):
        rng = np.random.default_rng(3)
        centers = np.linspace(-2,2,12); kappas = np.full(12,4.)
        rc = np.concatenate([rng.normal(c, .45, 150) for c in centers])
        window = np.repeat(np.arange(12),150)
        edges = pmf.edges_for(rc,width=.1)
        solver = HistogramWham(centers,kappas,edges,.6)
        bins = np.searchsorted(edges,rc,side='right')-1
        for w in (np.ones(len(rc)),np.exp(-.3*np.sin(rc))):
            f,_,err = solver.fit(np.bincount(bins,weights=w,minlength=len(edges)-1),np.bincount(window,weights=w))
            expected = pmf.wham(rc,window,centers,kappas,.6,edges,weights=w)[1]
            use = np.isfinite(expected)
            np.testing.assert_allclose(f[use],expected[use],atol=2e-6)
            self.assertLess(err,2e-9)

    def test_text_reader_ignores_other_tables_and_preserves_missing_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'pmf.txt'
            p.write_text('# diagnostic\n0 1 2 3\n# rc[A]  F[kcal/mol]  err[kcal/mol]\n'
                         '-2.000 1 .2\n-1.900 inf nan\n-1.800 3 .4\n\n# barrier 2\n')
            edges,F = read_profile_text(p)
            np.testing.assert_allclose(edges,[-2.05,-1.95,-1.85,-1.75])
            self.assertTrue(np.isinf(F[1]))

    def test_effective_width_controls_paired_shift(self):
        e=np.linspace(-5,1,61); x=(e[:-1]+e[1:])/2
        f=.5*(x+3)**2
        m=reference_metrics(e,f)
        self.assertAlmostEqual(m[2],pmf.KB*300*np.log(m[4]),places=12)


if __name__ == '__main__':
    unittest.main()
