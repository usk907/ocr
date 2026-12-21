import sys, unittest
from pathlib import Path
import numpy as np
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from analysis.odometer_localization import rotation_matrix, transform_points, inverse_transform_points

class CoordinateRoundTripTests(unittest.TestCase):
    def test_all_rotations_round_trip_corners_and_interior(self):
        width,height=765,1020
        points=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1],[137.25,604.75]])
        for orientation in range(4):
            with self.subTest(orientation=orientation):
                matrix,_=rotation_matrix(width,height,orientation)
                mapped=transform_points(points,matrix)
                recovered=inverse_transform_points(mapped,matrix)
                np.testing.assert_allclose(recovered,points,atol=1e-8)
                self.assertTrue(np.all(mapped[:,0]>=0))
                self.assertTrue(np.all(mapped[:,1]>=0))
    def test_identity(self):
        pts=np.array([[0.,0.],[18.5,40.25]])
        np.testing.assert_allclose(inverse_transform_points(transform_points(pts,np.eye(3)),np.eye(3)),pts,atol=1e-9)

if __name__=='__main__':unittest.main()
