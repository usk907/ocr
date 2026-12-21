import unittest
import numpy as np
from analysis.dashboard import extract
from analysis.engine import AnalyzerRegistry
from analysis.pipeline import DashboardAnalyzer


def det(text, x=0, y=0, w=100, score=.99):
    return {'text': text, 'confidence': score, 'box': [[x,y],[x+w,y],[x+w,y+20],[x,y+20]]}


class DashboardTests(unittest.TestCase):
    def test_inline_values_never_swapped(self):
        p = extract([det('ODO 50 km'), det('TRIP A 123.4 km', y=100)])
        self.assertEqual(p['odometer']['value'], 50)
        self.assertEqual(p['trip_a']['value'], 123.4)

    def test_vertical_and_horizontal(self):
        for boxes in ([det('ODO', w=40), det('123456', x=60), det('TRIP B', y=60), det('9.2', x=120,y=60)],
                      [det('ODO', w=100), det('123456', y=35), det('TRIP A', x=250), det('9.2', x=250,y=35)]):
            p = extract(boxes)
            self.assertEqual(p['odometer']['value'], 123456)
            self.assertEqual(len(p), 2)

    def test_zero_trip_and_unit_not_invented(self):
        p = extract([det('TRIP 0.0')])
        self.assertEqual(p['trip']['value'], 0)
        self.assertIsNone(p['trip']['unit'])

    def test_no_unlabelled_guesses(self):
        self.assertEqual(extract([det('313422'), det('50539', y=100), det('60', y=200)]), {})

    def test_no_default_tenths(self):
        self.assertEqual(extract([det('ODO 313422')])['odometer']['value'], 313422)

    def test_reject_artifacts(self):
        for text in ['123 km/h', '12:34', '9876543210', 'ODO 123 456', 'TEL 123456', '12/08/2026']:
            self.assertEqual(extract([det(text)]), {})

    def test_low_confidence(self):
        self.assertEqual(extract([det('ODO 123456', score=.7)]), {})

    def test_ambiguous_labels(self):
        self.assertEqual(extract([det('ODO 12345'), det('ODO 54321', y=100)]), {})

    def test_unit_association(self):
        p = extract([det('ODO 12345 mi'), det('TRIP B 8.5 km', y=100)])
        self.assertEqual(p['odometer']['unit'], 'mi')
        self.assertEqual(p['trip_b']['unit'], 'km')

    def test_attached_units_and_commas(self):
        p = extract([det('ODO 17,836km'), det('TRIP B 836.7mi', y=100)])
        self.assertEqual(p['odometer']['value'], 17836)
        self.assertEqual(p['odometer']['unit'], 'km')
        self.assertEqual(p['trip_b']['value'], 836.7)
        self.assertEqual(p['trip_b']['unit'], 'mi')

    def test_separate_label_attached_unit(self):
        p = extract([det('TRIP', w=40), det('836.7km', x=55)])
        self.assertEqual(p['trip']['value'], 836.7)

    def test_agreement_conflict_and_partial(self):
        class Engine:
            def __init__(self, responses): self.responses = iter(responses)
            def recognize(self, image): return next(self.responses, [])
        image = np.full((100,100,3), 128, dtype=np.uint8)
        for first, second, expected in [('ODO 12345', 'ODO 12345', 'SUCCESS'),
                                        ('ODO 12345', 'ODO 12346', 'REDO'),
                                        ('TRIP A 4.5', 'TRIP A 4.5', 'REDO')]:
            analyzer = DashboardAnalyzer(Engine([[det(first)], [det(second)]]), lambda im, _: im)
            result = analyzer.analyze(image)
            self.assertEqual(result['status'], expected)
            self.assertEqual(result['dashboardType'], 'unknown')
            self.assertEqual(result['redoRequired'], expected == 'REDO')
            self.assertEqual(result['allDetectedData'], result['rawOcr'])
            self.assertEqual(len(result['allDetectedData']), 2)
            if first.startswith('TRIP'):
                self.assertEqual(result['extractedData']['tripA']['value'], 4.5)
            elif expected == 'SUCCESS':
                self.assertEqual(result['extractedData']['odometer']['value'], 12345)
            else:
                self.assertNotIn('odometer', result['extractedData'])
                self.assertIn('conflicting_odometer', result['reasons'])

    def test_registry_rejects_unknown(self):
        with self.assertRaises(ValueError): AnalyzerRegistry().get('receipt')


if __name__ == '__main__': unittest.main()
