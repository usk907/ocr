import os, unittest
from unittest.mock import patch
import numpy as np, cv2
from analysis.reliability import Trial, _trial_provenance, resolve_full_trial_frame
from analysis.visual_pipeline import run_visual_shadow
class OrientationShadowTests(unittest.TestCase):
 def trial(self, ori, fam='full', dims=(5,7)):
  frame=np.zeros((dims[0],dims[1],3),np.uint8)
  return Trial('t',''+fam,[],{'odometer':{'value':12345}}, {},ori,
    _trial_provenance('f','p',frame,ori,'original','oriented_frame'))
 def test_all_orientations_pair_exact_pixels(self):
  src=np.arange(5*7*3,dtype=np.uint8).reshape(5,7,3)
  codes=[None,cv2.ROTATE_90_CLOCKWISE,cv2.ROTATE_90_COUNTERCLOCKWISE,cv2.ROTATE_180]
  for i,c in enumerate(codes):
   t=self.trial(i,dims=(5,7) if i in (0,3) else (7,5)); frame,err=resolve_full_trial_frame(src,t); self.assertIsNone(err)
   expected=src if c is None else cv2.rotate(src,c)
   self.assertTrue(np.array_equal(frame,expected))
 def test_missing_bad_dim_and_unsupported_skips(self):
  src=np.zeros((5,7,3),np.uint8)
  t=self.trial(0);t.provenance=None;self.assertEqual(resolve_full_trial_frame(src,t)[1],'provenance_unavailable')
  t=self.trial(0,dims=(6,7));self.assertEqual(resolve_full_trial_frame(src,t)[1],'frame_dimension_mismatch')
  t=self.trial(4);self.assertEqual(resolve_full_trial_frame(src,t)[1],'unsupported_orientation')
  t=self.trial(0,fam='region');self.assertEqual(resolve_full_trial_frame(src,t)[1],'unsupported_trial_family')
 def test_shadow_disabled_does_not_localize(self):
  with patch.dict(os.environ,{'OCR_VISUAL_SHADOW':'0'}), patch('analysis.visual_pipeline.locate_odometer_windows') as loc:
   self.assertEqual(run_visual_shadow(np.zeros((4,4,3),np.uint8),[{}],12345),[]);loc.assert_not_called()
 def test_exception_isolated_and_metadata_passed(self):
  img=np.zeros((20,40,3),np.uint8); prov={'available':True,'image_dimensions':{'height':20,'width':40},'frame_id':'f','orientation':2}
  proposal={'sourceText':'12345','image':img,'leftPadding':0,'rightPadding':0}
  with patch.dict(os.environ,{'OCR_VISUAL_SHADOW':'1'}), patch('analysis.visual_pipeline.locate_odometer_windows',return_value=[proposal]) as loc, patch('analysis.visual_pipeline.verify_odometer_candidate',side_effect=RuntimeError('diagnostic')):
   result=run_visual_shadow(img,[{'text':'12345'}],12345,provenance=prov,trial_name='rotated_90_ccw')
   loc.assert_called_once();self.assertEqual(result,[])
 def test_dimension_mismatch_skip(self):
  with patch.dict(os.environ,{'OCR_VISUAL_SHADOW':'1'}):
   r=run_visual_shadow(np.zeros((4,4,3),np.uint8),[{}],12345,provenance={'available':True,'image_dimensions':{'height':5,'width':4}})
   self.assertEqual(r[0]['reason'],'frame_dimension_mismatch')
if __name__=='__main__':unittest.main()
