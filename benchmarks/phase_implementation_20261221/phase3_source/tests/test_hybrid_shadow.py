import unittest
from types import SimpleNamespace

import numpy as np

from analysis.acceptance import odometer_decision
from analysis.hybrid_shadow import collect_hybrid_proposals
from analysis.recognition import OpenOCRRecognizer
from analysis.validation import format_response


class HybridShadowTests(unittest.TestCase):
    def test_ctc_keeps_repeated_digits_separated_by_blank(self):
        recognizer = OpenOCRRecognizer.__new__(OpenOCRRecognizer)
        recognizer.tokens = ['', '0', '1']
        recognizer.output_kind = 'probabilities'
        reading = recognizer._decode(np.array([[.05,.9,.05],[.1,.8,.1],[.9,.05,.05],[.1,.8,.1]]))
        self.assertEqual(reading['text'], '00')
        self.assertEqual(len(reading['characters']), 2)

    def test_shadow_candidates_always_require_review(self):
        detector = SimpleNamespace(detect=lambda image: [{'box':[10,10,120,30], 'score': .98}])
        def ocr(image):
            return [{'text':'ODO 12345','confidence':.99,'box':[[15,10],[100,10],[100,25],[15,25]]}]
        result = collect_hybrid_proposals(np.zeros((100,180,3),dtype=np.uint8), detector, ocr,
                                          lambda crops: SimpleNamespace(txts=['12345']*len(crops)), limit=1)
        self.assertTrue(result['candidates'][0]['requiresReview'])
        self.assertEqual(result['candidates'][0]['rapidReading']['value'],12345)

    def test_inferred_analog_export_requires_independent_evidence(self):
        item = {'value': 39009, 'digits': '39009', 'identity': 'inferred', 'confidence': .92,
                'level':'high', 'requiresReview':False}
        response = format_response({'dashboardType':'analog_dial_possible','status':'SUCCESS','redoRequired':False,
                                    'extractedData':{'odometer':item},'candidateParameters':[dict(item,field='odometer')]})
        self.assertEqual(response['extractedData']['odometer']['value'],39009)
        self.assertFalse(response['odometerAccepted'])
        self.assertTrue(response['extractedData']['odometer']['requiresReview'])
        self.assertIn('mechanical_digits_unverified', response['odometerDecision']['reasons'])
