import unittest
import numpy as np
from analysis.odometer_localization import (transform_points,inverse_transform_points,rotation_matrix,normalize_digit_box,locate_odometer_windows)
class CoordinateTests(unittest.TestCase):
 def test_identity_and_rotations_asymmetric_landmark(self):
  pt=np.array([[2.,1.]])
  self.assertTrue(np.allclose(transform_points(pt,np.eye(3)),pt))
  for ori,expected in [(1,[[3,2]]),(2,[[1,1]]),(3,[[1,3]])]:
   m,_=rotation_matrix(4,5,ori); q=transform_points(pt,m); self.assertTrue(np.allclose(q,expected)); self.assertTrue(np.allclose(inverse_transform_points(q,m),pt))
 def test_resize_crop_affine_perspective(self):
  p=np.array([[3.,4.]])
  scale=np.diag([2.,3.,1.]); self.assertTrue(np.allclose(transform_points(p,scale),[[6,12]]))
  crop=np.array([[1.,0.,-10],[0.,1.,-20],[0,0,1.]])
  self.assertTrue(np.allclose(inverse_transform_points(transform_points(p+[[10,20]],crop),crop),p+[[10,20]]))
  aff=np.array([[1,0,2],[0,1,-1]],float); self.assertTrue(np.allclose(inverse_transform_points(transform_points(p,aff),aff),p))
  hom=np.array([[1,0,0],[0,1,0],[.01,.02,1]],float); self.assertTrue(np.allclose(inverse_transform_points(transform_points(p,hom),hom),p))
 def test_chain(self):
  p=np.array([[2.,1.] ]); m,_=rotation_matrix(4,5,1); chain=np.array([[2,0,0],[0,2,0],[0,0,1.]]) @ m
  self.assertTrue(np.allclose(inverse_transform_points(transform_points(p,chain),chain),p))
 def test_vertical_box_and_invalid_boxes(self):
  b=[[10,2],[18,2],[18,30],[10,30]]; n=normalize_digit_box(b); self.assertIsNotNone(n); self.assertEqual(n.shape,(4,2))
  self.assertIsNone(normalize_digit_box([[0,0],[0,0],[0,0],[0,0]])); self.assertIsNone(normalize_digit_box([[float('nan'),0],[1,0],[1,1],[0,1]]))
 def test_missing_metadata_legacy_and_bounds(self):
  image=np.zeros((60,120,3),np.uint8); d=[{'text':'12345','confidence':.99,'box':[[-5,10],[80,10],[80,30],[-5,30]]}]
  self.assertEqual(locate_odometer_windows(image,d),[])
  self.assertEqual(locate_odometer_windows(image,d,provenance={'available':False}),[])
  good=[{'text':'12345','confidence':.99,'box':[[10,10],[100,10],[100,35],[10,35]]}]
  self.assertTrue(locate_odometer_windows(image,good))
if __name__=='__main__': unittest.main()
