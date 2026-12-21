import unittest,cv2,numpy as np
from analysis.digit_count import estimate_digit_count
from analysis.visual_verification import verify_odometer_candidate
class DigitCountTests(unittest.TestCase):
 def image(self,text='314159',spacing=52):
  im=np.full((90,spacing*len(text)),255,np.uint8)
  for i,ch in enumerate(text):cv2.putText(im,ch,(i*spacing+4,70),cv2.FONT_HERSHEY_SIMPLEX,1.8,0,3,cv2.LINE_AA)
  return im
 def test_independent_estimate_structured_and_bounded(self):
  r=estimate_digit_count(self.image());self.assertIn('alternatives',r);self.assertLessEqual(len(r['alternatives']),3);self.assertIn('uncertain',r)
 def test_missing_leading_or_trailing_is_diagnostic_only(self):
  full=self.image('314159'); lead=self.image('14159'); trail=self.image('31415')
  for im in (full,lead,trail):
   r=estimate_digit_count(im);self.assertIn(r['estimatedCount'],(None,3,4,5,6,7))
 def test_invalid_and_ambiguous_windows(self):
  self.assertTrue(estimate_digit_count(None)['uncertain']); self.assertTrue(estimate_digit_count(np.zeros((5,8),np.uint8))['uncertain'])
 def test_hypothesis_comparison_does_not_change_reading(self):
  im=self.image('314159'); r=verify_odometer_candidate(im,'314159','mechanical')
  self.assertEqual(r['reading'],'314159');self.assertEqual(r['ocrDigitCount'],6);self.assertLessEqual(len(r['countHypotheses']),3)
if __name__=='__main__':unittest.main()
