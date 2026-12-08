"""Independent numerical/behavior checks for proposal #42 (no MD)."""
import unittest
import numpy as np
from scipy.integrate import quad
import reactant_coverage as c


class CoverageTests(unittest.TestCase):
    def test_integral_matches_independent_quadrature(self):
        for sigma in [.30,.55]:
            for lo in c.LOWERS:
                numeric=quad(lambda x:np.exp(-c.toy_F(x,sigma)/c.KT),lo,-1.,epsabs=1e-11)[0]
                self.assertAlmostEqual(c.toy_Z(lo,-1.,sigma),numeric,places=10)

    def test_interior_minimum_can_miss_most_population(self):
        x=np.linspace(-2.5,-1,10001)
        F=c.toy_F(x,.3)
        self.assertGreater(x[np.argmin(F)],-2.4)
        self.assertLess(c.toy_Z(-2.5,-1,.3)/c.toy_Z(-8,-1,.3),.3)

    def test_broad_basin_still_loses_mass_after_minimum_is_covered(self):
        self.assertGreater(1-c.toy_Z(-4,-1,.55)/c.toy_Z(-8,-1,.55),.1)

    def test_flat_edge_is_not_closed(self):
        x=np.linspace(-4,-1,301)
        self.assertFalse(c.edge_diagnostic(x,np.zeros_like(x),-4)['point_screen_pass'])

    def test_gap_is_unresolved(self):
        x=np.linspace(-4,-1,301);F=(x+3)**2;F[40]=np.inf
        self.assertFalse(c.edge_diagnostic(x,F,-4)['resolved'])

    def test_zero_and_length_conventions(self):
        x=np.linspace(-4,-1,301);F=(x+3)**2
        fr=c.normalized_basin_F(x,F)
        self.assertAlmostEqual(c.normalized_basin_F(x,F+13),fr+13,places=10)
        self.assertAlmostEqual(c.normalized_basin_F(x/10,F,length_A=.1),fr,places=10)
        a=c.edge_diagnostic(x,F,-4);b=c.edge_diagnostic(x,F+13,-4)
        self.assertAlmostEqual(a['edge_rise_kcal_mol'],b['edge_rise_kcal_mol'],places=10)

    def test_well_closed_basin_passes_point_screen(self):
        x=np.linspace(-5,-1,401);F=2*(x+3)**2
        self.assertTrue(c.edge_diagnostic(x,F,-5)['point_screen_pass'])


if __name__=='__main__':
    unittest.main()
