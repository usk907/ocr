import unittest,cv2,numpy as np
from analysis.decimal_verification import verify_decimal_evidence
from analysis.visual_verification import verify_odometer_candidate
class DecimalVerificationTests(unittest.TestCase):
 def mechanical(self, contrast=False):
  im=np.zeros((60,300,3),np.uint8)
  for i in range(6):
   x=i*50; bg=210 if contrast and i==5 else 35
   im[:,x:x+47]=bg;cv2.putText(im,str(i),(x+8,45),cv2.FONT_HERSHEY_SIMPLEX,1.2,(10,10,10) if bg>100 else (240,240,240),2)
   if i<5:cv2.line(im,(x+48,0),(x+48,59),(100,100,100),2)
  return im
 def test_uniform_mechanical_not_decimal_by_count(self):
  r=verify_decimal_evidence(self.mechanical(False),'mechanical',6);self.assertIn(r['classification'],('whole_candidate','uncertain'));self.assertFalse(r['supported'])
 def test_contrasting_final_wheel_not_conclusive(self):
  r=verify_decimal_evidence(self.mechanical(True),'mechanical',6);self.assertIn('contrast alone',r['uncertaintyReasons'][-1]);self.assertFalse(r['supported'])
 def test_digital_point_candidate_is_ambiguous(self):
  im=np.full((70,220),240,np.uint8)
  for i,ch in enumerate('1234'):cv2.putText(im,ch,(i*48+4,55),cv2.FONT_HERSHEY_SIMPLEX,1.4,25,3)
  cv2.circle(im,(72,62),3,20,-1)
  r=verify_decimal_evidence(im,'digital',4);self.assertIsNotNone(r['decimalPointEvidence']);self.assertIn(r['classification'],('digital_point_candidate','uncertain'))
 def test_missing_low_resolution_uncertain(self):
  self.assertEqual(verify_decimal_evidence(None,'digital')['classification'],'uncertain');self.assertFalse(verify_decimal_evidence(np.zeros((5,8),np.uint8),'digital')['supported'])
 def test_original_reading_unchanged(self):
  im=self.mechanical(False);r=verify_odometer_candidate(im,'123456','mechanical');self.assertEqual(r['reading'],'123456');self.assertIn('decimalEvidence',r)
if __name__=='__main__':unittest.main()
