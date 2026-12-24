"""Regression checks for opt-in dashboard recovery and detector filtering."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from analysis.detector import DisplayDetector, annotate
from analysis.dashboard import distance_confidence, semantic_candidates
from analysis.pipeline import DashboardAnalyzer, candidate_regions
from analysis.numeric_recognizer import recognize_display_crop
from analysis.validation import confirm, finalize, format_response, refine_candidates, validate


class IncrementalTests(unittest.TestCase):
    def test_repeated_spaced_ticks_exclude_only_inferred_reading(self):
        def observation(text, source, x, y, width):
            box = [[x, y], [x+width, y], [x+width, y+20], [x, y+20]]
            return dict(text=text, confidence=.98, box=box, originalBox=box,
                        orientation='original', sourcePass=source, level='high')
        raw = [observation('80 100', 'original', 20, 20, 100),
               observation('80 100', 'enhanced', 20, 20, 100),
               observation('80100', 'high_resolution', 20, 20, 100),
               observation('ODO 80100', 'original', 20, 90, 100)]
        raw += [observation(str(tick), 'original', 140, y, 20)
                for tick, y in [(20, 5), (40, 35), (60, 65)]]
        analyzer = DashboardAnalyzer(None, None)
        groups = analyzer.consolidate_ocr(raw)
        meta = {r['sourcePass']: {'orientation': 'original'} for r in raw}
        candidates, kind = semantic_candidates(groups, raw, meta)
        annotate(candidates, raw, [])
        validate(candidates, raw, groups, analyzer.spatial_overlap)
        for c in candidates:
            distance_confidence(c, raw, groups[c['groupId'] - 1], True)
        with patch.dict(os.environ, {'OCR_V2_EXCLUDE_DIAL_TICKS': '1'}):
            refine_candidates(candidates, raw, groups, analyzer.spatial_overlap, kind)
        inferred = next(c for c in candidates if c['identity'] == 'inferred')
        explicit = next(c for c in candidates if c['identity'] == 'explicit_label')
        self.assertEqual(inferred['suppressionReason'], 'observed_merged_dial_ticks')
        self.assertFalse(explicit.get('suppressed', False))

    def test_completed_empty_detector_result_is_reused(self):
        engine = Mock()
        engine.recognize.return_value = [dict(text=str(value), confidence=.95,
            box=[[x, 10], [x+8, 10], [x+8, 20], [x, 20]])
            for x, value in [(10, 20), (30, 40), (50, 60)]]
        detector = Mock()
        detector.detect.return_value = []
        analyzer = DashboardAnalyzer(engine, lambda image, _: image, detector)
        with patch.dict(os.environ, {'OCR_V2_REUSE_EMPTY_DETECTIONS': '1'}), patch(
                'analysis.pipeline.deskew_and_read_analog', return_value=([], {}, 0)):
            analyzer.analyze(np.zeros((100, 100, 3), np.uint8))
        self.assertEqual(detector.detect.call_count, 1)

    def test_visual_decimal_hypothesis_is_review_only(self):
        box = [[20, 10], [150, 10], [150, 40], [20, 40]]
        raw = [dict(text=digits, confidence=score, box=box, originalBox=box,
                    orientation='original', sourcePass=source, level='medium')
               for digits, score, source in [('012346', .86, 'original'), ('012345', .85, 'display_1_raw')]]
        analyzer = DashboardAnalyzer(None, None)
        groups = analyzer.consolidate_ocr(raw)
        meta = {r['sourcePass']: {'orientation': 'original'} for r in raw}
        candidates, kind = semantic_candidates(groups, raw, meta)
        annotate(candidates, raw, [{'box': [0, 0, 200, 100], 'score': .98}])
        validate(candidates, raw, groups, analyzer.spatial_overlap)
        for c in candidates:
            distance_confidence(c, raw, groups[c['groupId'] - 1], False)
        with patch.dict(os.environ, {'OCR_V2_DECIMAL_REVIEW': '1'}), patch(
                'analysis.validation.analyze_decimal_wheel', side_effect=[
                    {'status': 'whole', 'decimalConfidence': .97},
                    {'status': 'decimal', 'decimalConfidence': .97}]):
            refine_candidates(candidates, raw, groups, analyzer.spatial_overlap, kind,
                              image=np.zeros((100, 200, 3), np.uint8))
            response = format_response(finalize(dict(rawOcr=raw, consolidatedOcr=groups,
                candidateParameters=candidates, parameters=confirm(candidates), dashboardType=kind)))
        self.assertEqual(response['candidateParameters'][0]['digits'], '01234.5')
        self.assertTrue(response['candidateParameters'][0]['requiresReview'])
        self.assertFalse(response['odometerAccepted'])
        self.assertTrue(response['redoRequired'])

    def test_duplicate_detections_do_not_count_as_distinct_passes(self):
        crop = np.zeros((50, 200, 3), np.uint8)
        detection = dict(text='01234', confidence=.99,
                         box=[[20, 10], [150, 10], [150, 40], [20, 40]])
        with patch.dict(os.environ, {'OCR_NUMERIC_DISTINCT_EVIDENCE': '1'}):
            result = recognize_display_crop(crop, lambda frame: [detection, detection], num_variants=1)
        self.assertEqual(result['best']['supportCount'], 1)
        self.assertIn('insufficient_distinct_passes', result['reasons'])

    def test_padding_and_semantic_priority(self):
        def group(text, score, x):
            return {'originalBox': [[x, 30], [x+20, 30], [x+20, 50], [x, 50]],
                    'candidates': [{'text': text, 'maxRecognitionScore': score}]}
        groups = [group('TRIP 9999', .99, 30), group('ODO 1234', .91, 80)]
        image = np.zeros((100, 200, 3), np.uint8)
        with patch.dict(os.environ, {'OCR_V2_PADDED_REGIONS': '1'}):
            regions = list(candidate_regions(groups, image, limit=1))
        self.assertEqual(regions[0][1], (55, 17, 71, 47))

    def test_prefilter_equivalence(self):
        rng = np.random.default_rng(123)
        rows = rng.uniform(0, 640, size=(1, 7, 8400)).astype(np.float32)
        rows[:, 4:] = rng.uniform(-.1, .4, size=(1, 3, 8400))
        rows[0, 4, :10] = .9
        rows[0, 5, :10] = .8
        rows[0, 0, 15] = np.nan
        rows[0, 4, 16] = np.inf
        args = (rows, 800, 400, .8, .8, 0, 160, .35)
        with patch.dict(os.environ, {'OCR_DETECTOR_PREFILTER': '0'}):
            before = DisplayDetector.decode(*args, class_ids=(0, 2))
        with patch.dict(os.environ, {'OCR_DETECTOR_PREFILTER': '1'}):
            after = DisplayDetector.decode(*args, class_ids=(0, 2))
        self.assertEqual(before, after)

    def test_verification_blocks_high_confidence_without_identity(self):
        candidate = dict(field='odometer', digits='01234', value=1234, confidence=.98,
                         level='high', identity='inferred', identitySupported=False,
                         reliablePassCount=1, passCount=1, requiresReview=True)
        with patch.dict(os.environ, {'OCR_V2_VERIFY_EARLY_EXIT': '1'}):
            response = format_response(finalize(dict(rawOcr=[], consolidatedOcr=[],
                candidateParameters=[candidate], parameters={}, dashboardType='unknown')))
        self.assertFalse(response['odometerAccepted'])
        self.assertTrue(response['redoRequired'])
        self.assertEqual(response['candidateParameters'][0]['digits'], '01234')


if __name__ == '__main__':
    unittest.main()
