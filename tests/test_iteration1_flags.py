"""Targeted OFF-vs-ON unit tests for Iteration 1 feature flags."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from analysis.dashboard import distance_confidence, parse_reading, semantic_candidates
from analysis.detector import annotate
from analysis.pipeline import DashboardAnalyzer, _has_digital_cluster_context
from analysis.validation import confirm, finalize, format_response, refine_candidates, validate


def _obs(text, name, orientation='original', score=0.98, x=10, y=10, w=120, h=24):
    box = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    return dict(text=text, confidence=score, sourcePass=name, orientation=orientation,
                box=box, originalBox=box, level='high')


def _run(rows):
    analyzer = DashboardAnalyzer(None, None)
    groups = analyzer.consolidate_ocr(rows)
    meta = {o['sourcePass']: dict(orientation=o['orientation']) for o in rows}
    candidates, kind = semantic_candidates(groups, rows, meta)
    annotate(candidates, rows, ())
    validate(candidates, rows, groups, analyzer.spatial_overlap)
    for c in candidates:
        g = next(g for g in groups if g['groupId'] == c['groupId'])
        distance_confidence(c, rows, g, kind == 'analog_dial_possible')
    refine_candidates(candidates, rows, groups, analyzer.spatial_overlap, kind)
    return finalize(dict(rawOcr=rows, consolidatedOcr=groups, candidateParameters=candidates,
                         parameters=confirm(candidates), dashboardType=kind))


class Iteration1FlagTests(unittest.TestCase):
    def test_digital_field_guard_off_vs_on_parse_and_selection(self):
        # Flag OFF: existing strict behavior unchanged.
        with patch.dict(os.environ, {'ODO_DIGITAL_FIELD_GUARD': '0'}, clear=False):
            self.assertIsNone(parse_reading('35860.'))
            self.assertIsNone(parse_reading('0 20881km'))
            self.assertIsNone(parse_reading('00 20881km'))
            rows_speedo = [_obs('80100', 'p1', score=1.0), _obs('65165', 'p2', score=0.97, y=80)]
            r_off = _run(rows_speedo)
            self.assertIn('80100', [c['digits'] for c in r_off['candidateParameters']])

        # Flag ON: trailing dot, leading icon prefix, merged speedo ticks, 3-digit TOTAL, TRP demotion.
        with patch.dict(os.environ, {'ODO_DIGITAL_FIELD_GUARD': '1'}, clear=False):
            self.assertEqual(parse_reading('35860.')['digits'], '35860')
            self.assertEqual(parse_reading('180699.')['digits'], '180699')
            self.assertEqual(parse_reading('0 20881km')['digits'], '20881')
            self.assertEqual(parse_reading('0 20881km')['unit'], 'km')
            self.assertEqual(parse_reading('00 20881km')['digits'], '20881')
            # Never strips leading zeros or fabricates digits.
            self.assertEqual(parse_reading('035904')['digits'], '035904')
            self.assertIsNone(parse_reading('123.'))

            # ODO V 10: merged speedo tick '80100' rejected, '65165' survives.
            r_on = _run([_obs('80100', 'p1', score=1.0), _obs('65165', 'p2', score=0.97, y=80)])
            digits = [c['digits'] for c in r_on['candidateParameters'] if c['field'] == 'odometer']
            self.assertNotIn('80100', digits)
            self.assertIn('65165', digits)

            # ODO V 32: 3-digit TOTAL accepted as odometer candidate when TOTAL label is nearby.
            r_3d = _run([_obs('TOTAL', 'p1', x=10, y=10, w=60), _obs('679', 'p1', x=80, y=10, w=50)])
            odo_c = [c for c in r_3d['candidateParameters'] if c['field'] == 'odometer']
            self.assertTrue(any(c['digits'] == '679' for c in odo_c))

            # Without ODO/TOTAL context, bare 3-digit number still excluded.
            r_3d_no = _run([_obs('679', 'p1', x=80, y=10, w=50)])
            self.assertFalse(any(c['digits'] == '679' for c in r_3d_no['candidateParameters']))

            # odo_0619: unlabelled '2919' adjacent to 'TRP A' demoted to trip, '101221' remains odometer.
            r_trip = _run([
                _obs('TRP A', 'p1', x=10, y=10, w=50),
                _obs('2919', 'p1', x=65, y=10, w=60),
                _obs('101221', 'p1', x=10, y=90, w=120),
            ])
            by_d = {c['digits']: c['field'] for c in r_trip['candidateParameters']}
            self.assertEqual(by_d.get('2919'), 'trip')
            self.assertEqual(by_d.get('101221'), 'odometer')

    def test_skip_analog_deskew_for_digital_flag(self):
        digital_raw = [{'text': 'ODO'}, {'text': '197305 km'}, {'text': '100'}]
        pure_analog_raw = [{'text': '40'}, {'text': '60'}, {'text': '80'}, {'text': 'km/h'}]
        self.assertTrue(_has_digital_cluster_context(digital_raw))
        self.assertFalse(_has_digital_cluster_context(pure_analog_raw))

        img = np.full((240, 320, 3), 120, dtype=np.uint8)
        class FakeEng:
            def recognize(self, _f):
                return [
                    {'text': 'ODO', 'confidence': 0.99, 'box': [[10, 10], [60, 10], [60, 30], [10, 30]]},
                    {'text': '20', 'confidence': 0.99, 'box': [[10, 50], [40, 50], [40, 70], [10, 70]]},
                    {'text': '40', 'confidence': 0.99, 'box': [[50, 50], [80, 50], [80, 70], [50, 70]]},
                    {'text': '60', 'confidence': 0.99, 'box': [[90, 50], [120, 50], [120, 70], [90, 70]]},
                ]
        analyzer = DashboardAnalyzer(FakeEng(), lambda im, _: im)
        with patch.dict(os.environ, {'ODO_SKIP_ANALOG_DESKEW_FOR_DIGITAL': '0'}, clear=False):
            r_off = analyzer.analyze(img)
            self.assertEqual(r_off['dashboardType'], 'analog_dial_possible')
        with patch.dict(os.environ, {'ODO_SKIP_ANALOG_DESKEW_FOR_DIGITAL': '1'}, clear=False):
            r_on = analyzer.analyze(img)
            self.assertEqual(r_on['dashboardType'], 'unknown')
            self.assertFalse(any(p['name'].startswith('analog_deskew') for p in r_on['passes']))

    def test_digital_auto_accept_off_vs_on_and_guards(self):
        upright_rows = [
            _obs('17711 km', 'original', 'original', score=0.98),
            _obs('17711 km', 'enhanced', 'original', score=0.97),
        ]
        # Flag OFF: stays unaccepted / review or retake.
        with patch.dict(os.environ, {'ODO_DIGITAL_AUTO_ACCEPT': '0'}, clear=False):
            r_off = _run(upright_rows)
            pub_off = format_response(r_off)
            self.assertFalse(pub_off['odometerAccepted'])

        # Flag ON: upright, rec>=0.95, passCount>=2, unit='km', zero conflict -> accepted.
        with patch.dict(os.environ, {'ODO_DIGITAL_AUTO_ACCEPT': '1'}, clear=False):
            r_on = _run(upright_rows)
            pub_on = format_response(r_on)
            self.assertEqual(r_on['status'], 'SUCCESS')
            self.assertTrue(pub_on['odometerAccepted'])
            self.assertEqual(pub_on['odometerDecision']['state'], 'accepted')
            self.assertEqual(pub_on['extractedData']['odometer']['digits'], '17711')

            # Rotated orientation (like odo_0005.jpg 'ccw') must NOT auto-accept.
            rot_rows = [_obs('669081', p, 'ccw', score=0.995) for p in ('ccw', 'enh', 'hi')]
            r_rot = _run(rot_rows)
            self.assertFalse(format_response(r_rot)['odometerAccepted'])

            # Analog dial must NOT auto-accept via digital gate.
            analog_rows = (
                [_obs('47862', p, 'original', score=0.99) for p in ('original', 'enhanced')]
                + [_obs(str(v), 'original', x=250, y=y, w=40) for v, y in ((20, 10), (40, 50), (60, 90))]
            )
            r_ana = _run(analog_rows)
            self.assertEqual(r_ana['dashboardType'], 'analog_dial_possible')
            self.assertFalse(format_response(r_ana)['odometerAccepted'])

            # Unresolved trip ambiguity must block auto-accept.
            trip_rows = upright_rows + [_obs('TRIP A ---', 'original', y=90)]
            r_tr = _run(trip_rows)
            self.assertFalse(format_response(r_tr)['odometerAccepted'])

            # Conflicting ODO readings must block auto-accept.
            conf_rows = upright_rows + [_obs('17712 km', 'other', 'original', score=0.97)]
            r_cf = _run(conf_rows)
            self.assertFalse(format_response(r_cf)['odometerAccepted'])


if __name__ == '__main__':
    unittest.main()
