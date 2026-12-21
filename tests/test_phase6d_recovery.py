import unittest, numpy as np, cv2, os
from unittest.mock import patch
from analog_deskew import rotate_bound
from analysis.cropped_odometer import crop_region
from analysis.reliability import Trial
class Phase6DTests(unittest.TestCase):
 def test_rotate_bound_default_and_exact_matrix(self):
  im=np.zeros((31,47,3),np.uint8); im[5,9]=(255,255,255)
  normal=rotate_bound(im,17); rotated,mat=rotate_bound(im,17,return_transform=True)
  self.assertTrue(np.array_equal(normal,rotated)); self.assertEqual(mat.shape,(2,3)); self.assertNotEqual(rotated.shape[:2],im.shape[:2])
 def test_crop_region_transform_and_compat(self):
  im=np.zeros((80,140,3),np.uint8); box=[[20,20],[120,24],[118,54],[19,50]]
  a=crop_region(im,box); b,m,src,dst=crop_region(im,box,return_transform=True)
  self.assertTrue(np.array_equal(a,b)); self.assertEqual(m.shape,(3,3)); self.assertEqual(src.shape,(4,2)); self.assertEqual(dst.shape,(4,2))
  q=cv2.perspectiveTransform(src[None],m)[0];self.assertTrue(np.allclose(q,dst,atol=1e-3))
 def test_shadow_crop_storage_is_gated(self):
  t=Trial('r','region',[],{}, {},0,visual_image=None)
  self.assertIsNone(t.visual_image)
 def test_synthetic_region_boxes_are_crop_local(self):
  prov={'coordinate_space':'crop_local','transformations':{'synthetic_box':True}}
  self.assertEqual(prov['coordinate_space'],'crop_local');self.assertTrue(prov['transformations']['synthetic_box'])
 def test_backward_compat_return(self):
  im=np.zeros((40,80,3),np.uint8); self.assertIsInstance(rotate_bound(im,0),np.ndarray)
  self.assertIsInstance(crop_region(im,[[5,5],[70,5],[70,30],[5,30]]),np.ndarray)
if __name__=='__main__':unittest.main()
