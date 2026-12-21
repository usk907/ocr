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
    def test_explicit_end_to_end_export_class_filter(self):
        a=np.array([[[20,30,100,60,.9,1],[120,30,200,60,.99,2]]],dtype=np.float32)
        r=DisplayDetector.decode(a,640,640,1,1,0,0,.35,output_format='end_to_end_xyxy',class_ids=(1,))
        self.assertEqual([d['box'] for d in r],[[20,30,80,30]])
        self.assertEqual(r[0]['classId'],1)
    def test_location_not_acceptance(self):
        c=[dict(rawIndices=[0],identity='inferred',confidence=.5,passCount=1,requiresReview=True)]
        annotate(c,[dict(originalBox=[[10,10],[30,10],[30,20],[10,20]])],[dict(box=[0,0,40,40],score=.9)])
        self.assertTrue(c[0]['displaySupported']); self.assertTrue(c[0]['requiresReview'])
