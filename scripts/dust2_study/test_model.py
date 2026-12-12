"""Проверки геометрических допусков и угловой оболочки."""
import unittest
import numpy as np
from model import plane, limits, footprint, rose

class Geometry(unittest.TestCase):
    def test_plane(self):
        xy=footprint(.426,0)
        theta,residual,center=plane(xy,2+.1*xy[:,0])
        self.assertAlmostEqual(theta,5.710593,places=5)
        self.assertAlmostEqual(residual,0)
        self.assertAlmostEqual(center,2)

    def test_failure_does_not_mix_slope_and_roughness(self):
        self.assertEqual(limits(9,.02,8,.025),"slope")
        self.assertEqual(limits(3,.03,8,.025),"roughness")

    def test_fixed_yaw_keeps_same_square(self):
        a,b=footprint(.426,0),footprint(.426,np.pi/4)
        np.testing.assert_allclose(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
        self.assertGreater(b[:,0].max(),a[:,0].max())

    def test_roll_pitch_grid(self):
        self.assertEqual(len(rose(False)),2)
        self.assertIn((1,-1),rose(True))

if __name__=="__main__":
    unittest.main()
