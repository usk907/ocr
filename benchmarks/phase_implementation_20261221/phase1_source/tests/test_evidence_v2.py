import unittest
import numpy as np,cv2
from analysis.digit_count import estimate_digit_count

class PhysicalEvidenceV2(unittest.TestCase):
    def test_blank_window_cannot_verify_digit_count(self):
        for value in (0,127,255):
            result=estimate_digit_count(np.full((50,180),value,np.uint8))
            self.assertTrue(result['uncertain'])
            self.assertIsNone(result['estimatedCount'])
            self.assertIn('insufficient_contrast',result['reasons'])
    def test_partition_endpoints_do_not_prove_unclipped_digits(self):
        image=np.full((80,270),255,np.uint8)
        cv2.putText(image,'314159',(-12,62),cv2.FONT_HERSHEY_SIMPLEX,1.6,0,3)
        result=estimate_digit_count(image)
        for key in ('completeness','firstClipped','lastClipped'):
            self.assertIsNone(result[key],key)
    def test_inverted_display_reports_matching_polarity(self):
        image=np.full((80,270),255,np.uint8)
        cv2.putText(image,'314159',(5,62),cv2.FONT_HERSHEY_SIMPLEX,1.6,0,3)
        a,b=estimate_digit_count(image),estimate_digit_count(255-image)
        self.assertNotEqual(a['foregroundPolarity'],b['foregroundPolarity'])
        self.assertEqual([r['count'] for r in a['alternatives']],[r['count'] for r in b['alternatives']])
if __name__=='__main__':unittest.main()
