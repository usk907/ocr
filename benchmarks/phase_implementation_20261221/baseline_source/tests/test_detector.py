import unittest
import numpy as np
from analysis.detector import DisplayDetector, annotate
class DetectorTests(unittest.TestCase):
    def test_decode_letterbox(self):
        a=np.array([[[320],[320],[160],[80],[.9]]],dtype=np.float32)
        r=DisplayDetector.decode(a,640,320,1,1,0,160,.35)
        self.assertEqual(r[0]['box'],[240,120,160,80])
    def test_no_detection(self):
        self.assertEqual(DisplayDetector.decode(np.zeros((1,5,2)),640,640,1,1,0,0,.35),[])
    def test_location_not_acceptance(self):
        c=[dict(rawIndices=[0],identity='inferred',confidence=.5,passCount=1,requiresReview=True)]
        annotate(c,[dict(originalBox=[[10,10],[30,10],[30,20],[10,20]])],[dict(box=[0,0,40,40],score=.9)])
        self.assertTrue(c[0]['displaySupported']); self.assertTrue(c[0]['requiresReview'])
