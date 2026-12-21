import unittest
import numpy as np
from analysis.pipeline import DashboardAnalyzer
from analysis.validation import finalize
class TestPolicy(unittest.TestCase):
    def test_redo_preserves(self):
        r=finalize(dict(rawOcr=[{'text':'12345'}],parameters={'trip':{'value':12}},candidateParameters=[],consolidatedOcr=[]))
        self.assertEqual(r['status'],'REDO'); self.assertEqual(r['extractedData']['trip']['value'],12); self.assertEqual(len(r['allDetectedData']),1)
    def test_success_optional_missing(self):
        r=finalize(dict(rawOcr=[],parameters={'odometer':{'value':12345}},candidateParameters=[],consolidatedOcr=[]))
        self.assertFalse(r['redoRequired'])
    def test_empty(self):
        r=finalize(dict(rawOcr=[],parameters={},candidateParameters=[],consolidatedOcr=[]))
        self.assertTrue(r['redoRequired'])
    def test_pipeline(self):
        class Engine:
            def recognize(self,image): return [dict(text='12345',confidence=.98,box=[[10,10],[60,10],[60,25],[10,25]])]
        r=DashboardAnalyzer(Engine(),lambda im,lighting:im).analyze(np.zeros((100,150,3),dtype=np.uint8))
        self.assertEqual(r['status'],'REDO'); self.assertTrue(r['rawOcr']); self.assertTrue(r['unconfirmedData'])
    def test_high_confidence_candidate_promotion_and_normalization(self):
        r=finalize(dict(
            rawOcr=[],
            consolidatedOcr=[],
            parameters={},
            candidateParameters=[
                dict(field='trip_b',value=88.4,digits='88.4',unit=None,confidence=0.92,
                     maxRecognitionScore=0.98,meanRecognitionScore=0.98,passCount=2,hasConflict=False,requiresReview=True),
                dict(field='odometer',value=12345,digits='12345',unit=None,confidence=0.72,
                     maxRecognitionScore=0.88,meanRecognitionScore=0.88,passCount=2,hasConflict=False,requiresReview=True),
            ],
        ))
        self.assertEqual(r['status'],'SUCCESS')
        self.assertFalse(r['redoRequired'])
        self.assertEqual(r['extractedData']['tripB']['value'],88.4)
        self.assertFalse(r['extractedData']['tripB']['requiresReview'])
        self.assertFalse(r['candidateParameters'][0]['requiresReview'])
        self.assertTrue(r['candidateParameters'][1]['requiresReview'])
