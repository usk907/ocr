import os, unittest
from unittest.mock import patch
import numpy as np
from analysis.visual_pipeline import select_diagnostic_candidates,run_visual_shadow_candidates
class MultiCandidateTests(unittest.TestCase):
 def test_deduplicate_same_reading_physical_variant(self):
  p={'parent_frame_id':'source'}
  cs=[{'valid':True,'reading':'12345','provenance':p,'box_signature':(1,2),'key':'a'}, {'valid':True,'reading':'12345','provenance':p,'box_signature':(1,2),'key':'b'}]
  got,dups,skips=select_diagnostic_candidates(cs);self.assertEqual(len(got),1);self.assertEqual(dups,1)
 def test_different_reading_same_window_kept_and_winner_first(self):
  p={'parent_frame_id':'source'}; cs=[{'valid':True,'reading':x,'provenance':p,'box_signature':(1,2),'key':x} for x in ('12345','12346')]
  got,_,_=select_diagnostic_candidates(cs,legacy_key='12346');self.assertEqual(got[0]['key'],'12346');self.assertEqual(len(got),2)
 def test_invalid_provenance_rejected_and_shadow_off(self):
  cs=[{'valid':False,'reading':'12345'}];self.assertEqual(select_diagnostic_candidates(cs)[0],[])
  with patch.dict(os.environ,{'OCR_VISUAL_SHADOW':'0'}): self.assertEqual(run_visual_shadow_candidates(cs),{'results':[],'duplicates':0,'budgetSkips':0,'pairs':0})
 def test_sequential_bounded_calls(self):
  cs=[{'valid':True,'reading':str(12345+i),'key':str(i),'image':np.zeros((10,10,3),np.uint8),'detections':[], 'provenance':{'available':True}} for i in range(5)]
  with patch.dict(os.environ,{'OCR_VISUAL_SHADOW':'1'}),patch('analysis.visual_pipeline.run_visual_shadow',return_value=[{'status':'uncertain'}]) as v:
   r=run_visual_shadow_candidates(cs,legacy_key='0');self.assertEqual(v.call_count,4);self.assertLessEqual(r['pairs'],8);self.assertGreaterEqual(r['budgetSkips'],1)
if __name__=='__main__':unittest.main()
