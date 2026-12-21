import unittest
from analysis.dashboard import distance_confidence

class DistanceConfidenceTests(unittest.TestCase):
    def test_evidence_and_conflict(self):
        raw = [dict(confidence=.98, originalBox=[[0,0],[50,0],[50,10],[0,10]]) for _ in range(3)]
        c = dict(rawIndices=[0,1,2], passCount=3, identity='inferred', unit=None, displayScore=.8, requiresReview=True)
        g = dict(detectionCount=3, hasConflict=False)
        clean = distance_confidence(c,raw,g,True)
        self.assertTrue(c['requiresReview'])
        self.assertIsNone(c['confidenceEvidence']['digitCompleteness'])
        g.update(detectionCount=4,hasConflict=True)
        self.assertLess(distance_confidence(c,raw,g,True),clean)
        g.update(detectionCount=3,hasConflict=False)
        c['displayScore']=0
        self.assertLess(distance_confidence(c,raw,g,True),clean)
