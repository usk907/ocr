import unittest
from analysis.pipeline import DashboardAnalyzer
from analysis.dashboard import distance_confidence, semantic_candidates
from analysis.detector import annotate
from analysis.validation import confirm, finalize, format_response, refine_candidates, validate


def observation(text, name, orientation='original', score=.99, x=10, y=10, width=100):
    box = [[x,y],[x+width,y],[x+width,y+20],[x,y+20]]
    return dict(text=text, confidence=score, sourcePass=name, orientation=orientation,
                box=box, originalBox=box, level='high')


def analyze(rows, displays=()):
    analyzer = DashboardAnalyzer(None, None)
    groups = analyzer.consolidate_ocr(rows)
    meta = {o['sourcePass']: dict(orientation=o['orientation']) for o in rows}
    candidates, kind = semantic_candidates(groups, rows, meta)
    annotate(candidates, rows, displays)
    validate(candidates, rows, groups, analyzer.spatial_overlap)
    for c in candidates:
        distance_confidence(c, rows, next(g for g in groups if g['groupId'] == c['groupId']), kind == 'analog_dial_possible')
    refine_candidates(candidates, rows, groups, analyzer.spatial_overlap, kind)
    return finalize(dict(rawOcr=rows, consolidatedOcr=groups, candidateParameters=candidates,
                         parameters=confirm(candidates), dashboardType=kind))


def repeated(text='057321', orientation='original', context=True):
    rows = [observation(text, n, orientation) for n in ('base', 'enhanced', 'high')]
    if context:
        rows += [observation('RESET', n, orientation, y=100) for n in ('base', 'enhanced', 'high')]
    return rows


class AcceptanceTests(unittest.TestCase):
    def test_unlabelled_without_yolo(self):
        r = analyze(repeated())
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertEqual(r['extractedData']['odometer']['digits'], '057321')
        self.assertIsNone(r['extractedData']['odometer']['unit'])

    def test_labelled_and_no_optional_parameters(self):
        r = analyze(repeated('ODO 000123', context=False)[:2])
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertEqual(set(r['extractedData']), {'odometer'})

    def test_both_distances_precision(self):
        rows = repeated('ODO 000123') + [observation('TRIP A 02.30', n, y=60) for n in ('base','enhanced')]
        r = analyze(rows)
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertEqual(r['extractedData']['tripA']['digits'], '02.30')

    def test_no_trip_evidence_is_not_asserted_absence(self):
        r = analyze(repeated())
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertEqual(r['tripPresence'], 'not_observed')

    def test_displayed_unreadable_trip_preserves_odometer(self):
        r = analyze(repeated() + [observation('TRIP B ---', 'base', y=60)])
        self.assertEqual(r['status'], 'REDO')
        self.assertEqual(r['extractedData']['odometer']['value'], 57321)
        self.assertTrue(r['candidateParameters'])

    def test_uncertain_trip(self):
        r = analyze(repeated() + [observation('12.8', 'base', y=60, score=.6)])
        self.assertEqual(r['status'], 'REDO')
        self.assertEqual(r['tripPresence'], 'unknown')

    def test_missing_odometer_retains_trip(self):
        r = analyze(repeated('TRIP 1.20', context=False))
        self.assertEqual(r['status'], 'REDO')
        self.assertEqual(r['extractedData']['trip']['digits'], '1.20')

    def test_wrong_rotation_higher_recognition_and_partial(self):
        rows = repeated() + [observation('57321','rot','cw',.999, x=25, width=85),
                             observation('123750','upside','180',.75)]
        r = analyze(rows)
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertEqual(r['extractedData']['odometer']['digits'], '057321')
        self.assertEqual(len(r['candidateParameters']), 1)
        self.assertEqual(r['candidateParameters'][0]['digits'], '057321')

    def test_rotated_input_is_supported(self):
        rows = repeated(orientation='cw') + [observation('17320','original','original',.999)]
        self.assertEqual(analyze(rows)['status'], 'SUCCESS')

    def test_same_orientation_partial_unresolved(self):
        # Single-pass clipped substring from a secondary pass is suppressed.
        r = analyze(repeated() + [observation('57321','crop',x=25,width=85)])
        self.assertEqual(r['status'], 'SUCCESS')
        # Repeated multi-pass partial conflict in the same orientation still requires REDO.
        r2 = analyze(repeated() + [observation('57321', n, x=25, width=85) for n in ('crop1', 'crop2')])
        self.assertEqual(r2['status'], 'REDO')

    def test_longest_not_automatically_selected(self):
        rows = repeated('57321') + [observation('057321','rot','180',.999)]
        self.assertEqual(analyze(rows)['extractedData']['odometer']['digits'], '57321')

    def test_ambiguous_rotations(self):
        rows = repeated() + repeated('173205',orientation='180')
        for i, row in enumerate(rows[6:]):
            row['sourcePass'] += '_other'
        self.assertEqual(analyze(rows)['status'], 'REDO')

    def test_mechanical_dial_context(self):
        ticks = [observation(str(v),'base', x=200, y=y) for v,y in ((20,10),(40,50),(60,90))]
        # Lower-recognition or 4-digit unlabelled readings on analog dials still require REDO.
        low_rec = [observation('057321', n, 'original', 0.88) for n in ('base', 'enhanced', 'high')] + ticks
        r_low = analyze(low_rec, [dict(box=[0,0,120,40],score=.95)])
        self.assertEqual(r_low['status'], 'REDO')
        self.assertEqual(r_low['dashboardType'], 'analog_dial_possible')
        self.assertTrue(r_low['candidateParameters'][0]['mechanicalPrecisionUnverified'])
        # Clear 5- or 6-digit analog dial readings (>= 0.95 recognition, no conflict) promote to SUCCESS.
        rows = repeated(context=False) + ticks
        r = analyze(rows, [dict(box=[0,0,120,40],score=.95)])
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertFalse(r['redoRequired'])
        self.assertGreaterEqual(r['extractedData']['odometer']['confidence'], 0.92)
        self.assertEqual(r['extractedData']['odometer']['level'], 'high')
        self.assertFalse(r['extractedData']['odometer']['requiresReview'])
        labelled = repeated('ODO 057321.2',context=False) + ticks
        self.assertEqual(analyze(labelled)['status'], 'SUCCESS')

    def test_digital_distance_unit(self):
        self.assertEqual(analyze(repeated('057321 km',context=False))['status'], 'SUCCESS')

    def test_rpm_not_odometer(self):
        rows = repeated('6500') + [observation('RPM', n, x=115) for n in ('base','enhanced','high')]
        self.assertEqual(analyze(rows)['status'], 'REDO')

    def test_display_detection_alone_does_not_prove_identity_or_orientation(self):
        r = analyze(repeated(context=False), [dict(box=[0,0,120,40],score=.99)])
        self.assertEqual(r['status'], 'REDO')
        self.assertNotIn('odometer',r['extractedData'])

    def test_different_displays_ambiguous(self):
        rows = repeated() + [observation('123456',n,y=60) for n in ('base','enhanced','high')]
        self.assertEqual(analyze(rows)['status'], 'REDO')

    def test_separate_label(self):
        rows = repeated('000123',context=False)[:2]
        rows += [observation('ODO',n,x=120,width=40) for n in ('base','enhanced')]
        self.assertEqual(analyze(rows)['status'], 'SUCCESS')

    def test_comma_digits_and_varying_label_unit(self):
        rows = [observation('ODO 017,836km', 'base'), observation('017836', 'enhanced')]
        r = analyze(rows)
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertEqual(r['extractedData']['odometer']['digits'], '017836')
        self.assertEqual(r['extractedData']['odometer']['unit'], 'km')

    def test_incompatible_units(self):
        rows = repeated('ODO 12345 km') + [observation('ODO 12345 mi', 'other')]
        self.assertEqual(analyze(rows)['status'], 'REDO')

    def test_public_response_clean_and_deduplicated(self):
        r = analyze(repeated())
        public = format_response(r)
        self.assertNotIn('schemaVersion', r)
        self.assertNotIn('schemaVersion', public)
        self.assertEqual(len(r['rawOcr']), 6)
        self.assertEqual(len(public['allDetectedData']), 2)
        p = public['extractedData']['odometer']
        self.assertEqual(set(p), {'field','value','digits','unit','recognitionScore','confidence','level','requiresReview','decimalPosition'})
        import json
        for forbidden in ('Box','rawIndices','sourcePass','confidenceBreakdown','orientations','schemaVersion'):
            self.assertNotIn(forbidden, json.dumps(public))

    def test_high_confidence_odometer_skips_redo_even_with_unreadable_trip_and_no_unit(self):
        rows = repeated('ODO 057321') + [observation('TRIP B ---', 'base', y=60)]
        r = analyze(rows, [dict(box=[0, 0, 120, 40], score=.95)])
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertFalse(r['redoRequired'])
        self.assertFalse(r['extractedData']['odometer']['requiresReview'])
        self.assertIsNone(r['extractedData']['odometer']['unit'])

    def test_high_confidence_tripA_and_tripB_skip_redo_without_odometer(self):
        for label, expected_key in (('TRIP A 12.3', 'tripA'), ('TRIP B 45.6', 'tripB')):
            rows = repeated(label, context=False)
            r = analyze(rows, [dict(box=[0, 0, 120, 40], score=.95)])
            self.assertEqual(r['status'], 'SUCCESS')
            self.assertFalse(r['redoRequired'])
            self.assertIn(expected_key, r['extractedData'])
            self.assertFalse(r['extractedData'][expected_key]['requiresReview'])
            self.assertIsNone(r['extractedData'][expected_key]['unit'])

    def test_high_confidence_clipped_partial_does_not_block_success(self):
        r = finalize(dict(
            rawOcr=[],
            consolidatedOcr=[],
            parameters={},
            candidateParameters=[
                dict(field='odometer', value=94684, digits='94684', unit=None,
                     confidence=0.94, maxRecognitionScore=0.99, meanRecognitionScore=0.99,
                     passCount=3, hasConflict=False, requiresReview=True),
                dict(field='odometer', value=4684, digits='4684', unit=None,
                     confidence=0.25, maxRecognitionScore=0.98, meanRecognitionScore=0.98,
                     passCount=1, hasConflict=False, requiresReview=True),
            ],
        ))
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertFalse(r['redoRequired'])
        self.assertEqual(r['extractedData']['odometer']['value'], 94684)
        self.assertFalse(r['extractedData']['odometer']['requiresReview'])

    def test_high_confidence_unclipped_digit_conflict_keeps_redo(self):
        r = finalize(dict(
            rawOcr=[],
            consolidatedOcr=[],
            parameters={},
            candidateParameters=[
                dict(field='trip_a', value=12.3, digits='12.3', unit='km',
                     confidence=0.93, maxRecognitionScore=0.99, meanRecognitionScore=0.99,
                     passCount=3, hasConflict=False, requiresReview=True),
                dict(field='trip_a', value=45.6, digits='45.6', unit='km',
                     confidence=0.80, maxRecognitionScore=0.96, meanRecognitionScore=0.96,
                     passCount=2, hasConflict=False, requiresReview=True),
            ],
        ))
        self.assertEqual(r['status'], 'REDO')
        self.assertTrue(r['redoRequired'])
        self.assertNotIn('tripA', r['extractedData'])

    def test_analog_dial_93312_prunes_weak_noise_933312_and_promotes_to_success(self):
        # Full pipeline path: 93312 (rec 1.0) + weak same-box noise 933312 + analog dial ticks.
        rows = (
            [observation('93312', n, 'original', 1.0) for n in ('original', 'enhanced', 'high_resolution')]
            + [observation('933312', 'center_recovery', 'original', 0.45)]
            + [observation(str(v), 'original', 'original', 0.99, x=200, y=y) for v, y in ((20, 10), (40, 50), (60, 90))]
        )
        r = analyze(rows)
        self.assertEqual(r['dashboardType'], 'analog_dial_possible')
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertFalse(r['redoRequired'])
        odo = r['extractedData']['odometer']
        self.assertEqual(odo['value'], 93312)
        self.assertGreaterEqual(odo['confidence'], 0.92)
        self.assertEqual(odo['level'], 'high')
        self.assertFalse(odo['requiresReview'])
        self.assertIsNone(odo['unit'])

        # Direct finalize path: 93312 at ~0.72 + weak 933312 noise at 0.047.
        r_direct = finalize(dict(
            dashboardType='analog_dial_possible',
            rawOcr=[],
            consolidatedOcr=[],
            parameters={},
            candidateParameters=[
                dict(field='odometer', value=93312, digits='93312', unit=None,
                     recognitionScore=1.0, maxRecognitionScore=1.0, meanRecognitionScore=1.0,
                     confidence=0.72, passCount=3, hasConflict=True, requiresReview=True),
                dict(field='odometer', value=933312, digits='933312', unit=None,
                     recognitionScore=0.50, maxRecognitionScore=0.50, meanRecognitionScore=0.50,
                     confidence=0.047, passCount=1, hasConflict=True, requiresReview=True),
            ],
        ))
        self.assertEqual(r_direct['status'], 'SUCCESS')
        self.assertFalse(r_direct['redoRequired'])
        self.assertEqual(r_direct['extractedData']['odometer']['value'], 93312)
        self.assertGreaterEqual(r_direct['extractedData']['odometer']['confidence'], 0.92)
        self.assertEqual(r_direct['extractedData']['odometer']['level'], 'high')
        self.assertFalse(r_direct['extractedData']['odometer']['requiresReview'])

    def test_phone_9838792835_and_keychain_zone_ignored_and_duplicates_collapsed(self):
        import numpy as np

        image = np.zeros((1000, 800, 3), dtype=np.uint8)
        # Mark physical dashboard (y=400) and keychain (y=850) positions in the image.
        image[395:405, 145:155, 0] = 200  # 1612
        image[395:405, 345:355, 0] = 120  # 61612
        image[845:855, 195:205, 1] = 200  # 9838792835
        image[845:855, 435:445, 1] = 120  # 554433

        def marker_box(mask, w_box=120, h_box=20):
            ys, xs = np.where(mask)
            if not len(ys):
                return None
            cy, cx = float(ys.mean()), float(xs.mean())
            return [[cx - w_box / 2, cy - h_box / 2], [cx + w_box / 2, cy - h_box / 2],
                    [cx + w_box / 2, cy + h_box / 2], [cx - w_box / 2, cy + h_box / 2]]

        class KeychainEngine:
            def recognize(self, frame):
                dets = []
                for mask, txt, conf, wb in (
                    (frame[:, :, 0] > 160, '1612', 0.62, 100),
                    ((frame[:, :, 0] > 80) & (frame[:, :, 0] <= 160), '61612', 0.55, 120),
                    (frame[:, :, 1] > 160, '9838792835', 0.99, 220),
                    ((frame[:, :, 1] > 80) & (frame[:, :, 1] <= 160), '554433', 0.99, 120),
                ):
                    box = marker_box(mask, w_box=wb)
                    if box:
                        dets.append(dict(text=txt, confidence=conf, box=box))
                return dets

        result = DashboardAnalyzer(KeychainEngine(), lambda im, _: im).analyze(image)
        public = format_response(result)
        candidate_digits = [c['digits'] for c in public['candidateParameters']]
        # 9838792835 (phone) and 554433 (bottom keychain zone) must never become candidates.
        self.assertNotIn('9838792835', candidate_digits)
        self.assertNotIn('983879', candidate_digits)
        self.assertNotIn('554433', candidate_digits)
        # Duplicate odometer candidates are collapsed to at most one highest-ranked entry.
        odo_candidates = [c for c in public['candidateParameters'] if c['field'] == 'odometer']
        self.assertEqual(len(odo_candidates), 1)
        self.assertEqual(odo_candidates[0]['digits'], '1612')
        # Raw OCR preservation remains 100% intact.
        raw_texts = {item['text'] for item in result['rawOcr']}
        self.assertIn('9838792835', raw_texts)
        self.assertIn('554433', raw_texts)

    def test_duplicate_odometer_candidates_collapsed_after_conflict_check(self):
        # Conflicting unclipped odometer candidates still yield REDO, then deduplicate to 1 best candidate.
        r = finalize(dict(
            rawOcr=[],
            consolidatedOcr=[],
            parameters={},
            candidateParameters=[
                dict(field='odometer', value=1612, digits='1612', unit=None,
                     recognitionScore=0.62, maxRecognitionScore=0.62, meanRecognitionScore=0.62,
                     confidence=0.45, passCount=2, hasConflict=False, requiresReview=True),
                dict(field='odometer', value=98387, digits='98387', unit=None,
                     recognitionScore=0.96, maxRecognitionScore=0.96, meanRecognitionScore=0.96,
                     confidence=0.78, passCount=3, hasConflict=False, requiresReview=True),
            ],
        ))
        self.assertEqual(r['status'], 'REDO')
        self.assertEqual(len(r['candidateParameters']), 1)
        self.assertEqual(r['candidateParameters'][0]['digits'], '98387')

    def test_analog_deskew_wired_with_central_fallback_and_yolo_crop(self):
        from unittest.mock import patch
        import numpy as np

        image = np.zeros((400, 600, 3), dtype=np.uint8)

        class TiltedAnalogEngine:
            def recognize(self, frame):
                # Standard passes only see speedo ticks (missing tilted odometer drum).
                return [
                    dict(text=str(v), confidence=0.98, box=[[20, 20 + i * 30], [50, 20 + i * 30], [50, 40 + i * 30], [20, 40 + i * 30]])
                    for i, v in enumerate((20, 40, 60, 80))
                ]

        deskew_det = [dict(text='93312', confidence=0.99, box=[[100.0, 120.0], [220.0, 120.0], [220.0, 150.0], [100.0, 150.0]])]

        # 1. Central 70% fallback when no YOLO box is available.
        with patch('analysis.pipeline.deskew_and_read_analog', return_value=(deskew_det, {'odometer': {'value': 93312, 'confidence': 0.99}}, -25.0)) as mock_deskew:
            res = DashboardAnalyzer(TiltedAnalogEngine(), lambda im, _: im).analyze(image)

        self.assertEqual(mock_deskew.call_count, 1)
        crop_arg = mock_deskew.call_args[0][0]
        # Central 70% of (400, 600) is (280, 420).
        self.assertEqual(crop_arg.shape[:2], (280, 420))
        self.assertEqual(res['dashboardType'], 'analog_dial_possible')
        self.assertIn('analog_deskew_-25deg', [p['name'] for p in res['passes']])
        self.assertEqual(res['status'], 'SUCCESS')
        self.assertFalse(res['redoRequired'])
        odo = res['extractedData']['odometer']
        self.assertEqual(odo['value'], 93312)
        self.assertGreaterEqual(odo['confidence'], 0.92)
        self.assertEqual(odo['level'], 'high')
        self.assertFalse(odo['requiresReview'])
        self.assertGreaterEqual(res['candidateParameters'][0]['uprightPassCount'], 1)

        # 2. YOLO box padded by 15% when detector returns a display box.
        class StubDetector:
            def detect(self, _img):
                return [{'box': [200, 100, 100, 100], 'score': 0.92}]

        with patch('analysis.pipeline.deskew_and_read_analog', return_value=(deskew_det, {'odometer': {'value': 93312, 'confidence': 0.99}}, 0.0)) as mock_deskew_yolo:
            res_yolo = DashboardAnalyzer(TiltedAnalogEngine(), lambda im, _: im, detector=StubDetector()).analyze(image)

        self.assertEqual(mock_deskew_yolo.call_count, 1)
        yolo_crop = mock_deskew_yolo.call_args[0][0]
        # Box [200, 100, 100, 100] padded by 15% (+15px each side) -> 130x130.
        self.assertEqual(yolo_crop.shape[:2], (130, 130))
        self.assertIn('analog_deskew_0deg', [p['name'] for p in res_yolo['passes']])
        self.assertEqual(res_yolo['status'], 'SUCCESS')
        self.assertEqual(res_yolo['extractedData']['odometer']['value'], 93312)

    def test_analog_dial_69128_suppresses_clipped_9128_and_promotes_to_success(self):
        # Full pipeline path: 69128 + secondary-pass clipped substring 9128 + analog dial ticks.
        rows = (
            [observation('69128', n, 'original', 0.99) for n in ('original', 'enhanced', 'high_resolution')]
            + [observation('9128', 'display_1_raw', 'original', 0.98, x=25, width=85)]
            + [observation(str(v), 'original', 'original', 0.99, x=200, y=y) for v, y in ((20, 10), (40, 50), (60, 90))]
        )
        r = analyze(rows)
        self.assertEqual(r['dashboardType'], 'analog_dial_possible')
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertFalse(r['redoRequired'])
        odo = r['extractedData']['odometer']
        self.assertEqual(odo['value'], 69128)
        self.assertGreaterEqual(odo['confidence'], 0.92)
        self.assertEqual(odo['level'], 'high')
        self.assertFalse(odo['requiresReview'])

        # Direct finalize path with clipped substring at 0.35 confidence (still suppressed).
        r_direct = finalize(dict(
            dashboardType='analog_dial',
            rawOcr=[],
            consolidatedOcr=[],
            parameters={},
            candidateParameters=[
                dict(field='odometer', value=69128, digits='69128', unit=None,
                     recognitionScore=0.99, maxRecognitionScore=0.99, meanRecognitionScore=0.99,
                     confidence=0.73, passCount=2, hasConflict=True, requiresReview=True),
                dict(field='odometer', value=9128, digits='9128', unit=None,
                     recognitionScore=0.98, maxRecognitionScore=0.98, meanRecognitionScore=0.98,
                     confidence=0.35, passCount=1, hasConflict=True, requiresReview=True),
            ],
        ))
        self.assertEqual(r_direct['status'], 'SUCCESS')
        self.assertFalse(r_direct['redoRequired'])
        self.assertEqual(r_direct['extractedData']['odometer']['value'], 69128)
        self.assertGreaterEqual(r_direct['extractedData']['odometer']['confidence'], 0.92)
        self.assertEqual(r_direct['extractedData']['odometer']['level'], 'high')
        self.assertFalse(r_direct['extractedData']['odometer']['requiresReview'])

    def test_phone_9838792835_and_keychain_zone_ignored_and_duplicates_collapsed(self):
        import numpy as np

        image = np.zeros((1000, 800, 3), dtype=np.uint8)
        # Mark physical dashboard (y=400) and keychain (y=850) positions in the image.
        image[395:405, 145:155, 0] = 200  # 1612
        image[395:405, 345:355, 0] = 120  # 61612
        image[845:855, 195:205, 1] = 200  # 9838792835
        image[845:855, 435:445, 1] = 120  # 554433

        def marker_box(mask, w_box=120, h_box=20):
            ys, xs = np.where(mask)
            if not len(ys):
                return None
            cy, cx = float(ys.mean()), float(xs.mean())
            return [[cx - w_box / 2, cy - h_box / 2], [cx + w_box / 2, cy - h_box / 2],
                    [cx + w_box / 2, cy + h_box / 2], [cx - w_box / 2, cy + h_box / 2]]

        class KeychainEngine:
            def recognize(self, frame):
                dets = []
                for mask, txt, conf, wb in (
                    (frame[:, :, 0] > 160, '1612', 0.62, 100),
                    ((frame[:, :, 0] > 80) & (frame[:, :, 0] <= 160), '61612', 0.55, 120),
                    (frame[:, :, 1] > 160, '9838792835', 0.99, 220),
                    ((frame[:, :, 1] > 80) & (frame[:, :, 1] <= 160), '554433', 0.99, 120),
                ):
                    box = marker_box(mask, w_box=wb)
                    if box:
                        dets.append(dict(text=txt, confidence=conf, box=box))
                return dets

        result = DashboardAnalyzer(KeychainEngine(), lambda im, _: im).analyze(image)
        public = format_response(result)
        candidate_digits = [c['digits'] for c in public['candidateParameters']]
        # 9838792835 (phone) and 554433 (bottom keychain zone) must never become candidates.
        self.assertNotIn('9838792835', candidate_digits)
        self.assertNotIn('983879', candidate_digits)
        self.assertNotIn('554433', candidate_digits)
        # Duplicate odometer candidates are collapsed to at most one highest-ranked entry.
        odo_candidates = [c for c in public['candidateParameters'] if c['field'] == 'odometer']
        self.assertEqual(len(odo_candidates), 1)
        self.assertEqual(odo_candidates[0]['digits'], '1612')
        # Raw OCR preservation remains 100% intact.
        raw_texts = {item['text'] for item in result['rawOcr']}
        self.assertIn('9838792835', raw_texts)
        self.assertIn('554433', raw_texts)

    def test_duplicate_odometer_candidates_collapsed_after_conflict_check(self):
        # Conflicting unclipped odometer candidates still yield REDO, then deduplicate to 1 best candidate.
        r = finalize(dict(
            rawOcr=[],
            consolidatedOcr=[],
            parameters={},
            candidateParameters=[
                dict(field='odometer', value=1612, digits='1612', unit=None,
                     recognitionScore=0.62, maxRecognitionScore=0.62, meanRecognitionScore=0.62,
                     confidence=0.45, passCount=2, hasConflict=False, requiresReview=True),
                dict(field='odometer', value=98387, digits='98387', unit=None,
                     recognitionScore=0.96, maxRecognitionScore=0.96, meanRecognitionScore=0.96,
                     confidence=0.78, passCount=3, hasConflict=False, requiresReview=True),
            ],
        ))
        self.assertEqual(r['status'], 'REDO')
        self.assertEqual(len(r['candidateParameters']), 1)
        self.assertEqual(r['candidateParameters'][0]['digits'], '98387')

    def test_analog_deskew_wired_with_central_fallback_and_yolo_crop(self):
        from unittest.mock import patch
        import numpy as np

        image = np.zeros((400, 600, 3), dtype=np.uint8)

        class TiltedAnalogEngine:
            def recognize(self, frame):
                # Standard passes only see speedo ticks (missing tilted odometer drum).
                return [
                    dict(text=str(v), confidence=0.98, box=[[20, 20 + i * 30], [50, 20 + i * 30], [50, 40 + i * 30], [20, 40 + i * 30]])
                    for i, v in enumerate((20, 40, 60, 80))
                ]

        deskew_det = [dict(text='93312', confidence=0.99, box=[[100.0, 120.0], [220.0, 120.0], [220.0, 150.0], [100.0, 150.0]])]

        # 1. Central 70% fallback when no YOLO box is available.
        with patch('analysis.pipeline.deskew_and_read_analog', return_value=(deskew_det, {'odometer': {'value': 93312, 'confidence': 0.99}}, -25.0)) as mock_deskew:
            res = DashboardAnalyzer(TiltedAnalogEngine(), lambda im, _: im).analyze(image)

        self.assertEqual(mock_deskew.call_count, 1)
        crop_arg = mock_deskew.call_args[0][0]
        # Central 70% of (400, 600) is (280, 420).
        self.assertEqual(crop_arg.shape[:2], (280, 420))
        self.assertEqual(res['dashboardType'], 'analog_dial_possible')
        self.assertIn('analog_deskew_-25deg', [p['name'] for p in res['passes']])
        self.assertEqual(res['status'], 'SUCCESS')
        self.assertFalse(res['redoRequired'])
        odo = res['extractedData']['odometer']
        self.assertEqual(odo['value'], 93312)
        self.assertGreaterEqual(odo['confidence'], 0.92)
        self.assertEqual(odo['level'], 'high')
        self.assertFalse(odo['requiresReview'])
        self.assertGreaterEqual(res['candidateParameters'][0]['uprightPassCount'], 1)

        # 2. YOLO box padded by 15% when detector returns a display box.
        class StubDetector:
            def detect(self, _img):
                return [{'box': [200, 100, 100, 100], 'score': 0.92}]

        with patch('analysis.pipeline.deskew_and_read_analog', return_value=(deskew_det, {'odometer': {'value': 93312, 'confidence': 0.99}}, 0.0)) as mock_deskew_yolo:
            res_yolo = DashboardAnalyzer(TiltedAnalogEngine(), lambda im, _: im, detector=StubDetector()).analyze(image)

        self.assertEqual(mock_deskew_yolo.call_count, 1)
        yolo_crop = mock_deskew_yolo.call_args[0][0]
        # Box [200, 100, 100, 100] padded by 15% (+15px each side) -> 130x130.
        self.assertEqual(yolo_crop.shape[:2], (130, 130))
        self.assertIn('analog_deskew_0deg', [p['name'] for p in res_yolo['passes']])
        self.assertEqual(res_yolo['status'], 'SUCCESS')
        self.assertEqual(res_yolo['extractedData']['odometer']['value'], 93312)


if __name__ == '__main__':
    unittest.main()
