import unittest

from training.reconcile_ground_truth import group_images, resolve_reading


class GroundTruthReconciliationTests(unittest.TestCase):
    def test_preserves_explicit_digits_and_detects_conflicts(self):
        result = resolve_reading([{'mileage': '123.0', 'digits': '000123.0'}, {'mileage': '123'}])
        self.assertEqual(result['status'], 'verified_numeric')
        self.assertEqual(result['digits'], '000123.0')
        self.assertEqual(resolve_reading([{'mileage': '123'}, {'mileage': '124'}])['status'],
                         'conflicting_verified_evidence')
        self.assertEqual(resolve_reading([{'hard_negative': True}])['status'], 'verified_negative')

    def test_transitive_grouping(self):
        result = group_images({'a', 'b', 'c', 'd'}, {'duplicate': {'a', 'b'}, 'vehicle': {'b', 'c'}})
        self.assertEqual(result['a'], result['b'])
        self.assertEqual(result['b'], result['c'])
        self.assertNotEqual(result['a'], result['d'])
