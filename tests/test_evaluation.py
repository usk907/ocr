import unittest
from benchmarks.evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def pred(self, value, status='success'):
        return {'image': 'a.jpg', 'sha256': 'abc', 'result': {'status': status, 'extractedData': {'odometer': {'value': value, 'confidence': .95, 'level': 'high', 'requiresReview': False}}, 'processingTimeSec': 1}}

    def test_unverified_success_is_not_correct(self):
        rows, summary = evaluate([self.pred(123)], [])
        self.assertEqual(rows[0]['outcome'], 'unverified')
        self.assertIsNone(summary['overall']['exact_match_odometer_accuracy'])

    def test_exact_matches_and_errors(self):
        truth = {'image': 'a.jpg', 'sha256': 'abc', 'verification_status': 'verified', 'reviewer': 'human', 'odometer': '123.0'}
        for value, status, outcome in [(123, 'success', 'correct'), (124, 'success', 'incorrect_accepted'), (None, 'redo', 'redo')]:
            rows, _ = evaluate([self.pred(value, status)], [truth])
            self.assertEqual(rows[0]['outcome'], outcome)

    def test_hash_mismatch_fails(self):
        with self.assertRaises(ValueError):
            evaluate([self.pred(123)], [{'image': 'a.jpg', 'sha256': 'wrong'}])

    def test_errors_count_against_accuracy(self):
        truth = {'image': 'a.jpg', 'verification_status': 'verified', 'reviewer': 'human', 'odometer': '123'}
        _, summary = evaluate([{'image': 'a.jpg', 'sha256': 'abc', 'error': 'failed'}], [truth])
        self.assertEqual(summary['overall']['exact_match_odometer_accuracy'], 0)
        self.assertIsNone(summary['overall']['accepted_reading_precision'])

    def test_accepting_trip_as_absent_odometer_is_wrong(self):
        truth = {'image': 'a.jpg', 'verification_status': 'verified', 'reviewer': 'human', 'odometer': '', 'trip': '123', 'readable': 'yes'}
        rows, summary = evaluate([self.pred(123)], [truth])
        self.assertEqual(rows[0]['outcome'], 'incorrect_accepted')
        self.assertEqual(summary['overall']['accepted_reading_precision'], 0)

    def test_review_is_separate_from_automatic_acceptance(self):
        pred = self.pred(123)
        pred['result']['extractedData']['odometer']['requiresReview'] = True
        truth = {'image': 'a.jpg', 'verification_status': 'verified', 'reviewer': 'human', 'odometer': '123'}
        rows, summary = evaluate([pred], [truth])
        self.assertEqual(rows[0]['outcome'], 'review_correct')
        self.assertIsNone(summary['overall']['accepted_reading_precision'])
        self.assertEqual(summary['overall']['exact_match_odometer_accuracy'], 1)

    def test_trip_aliases_and_explicit_negative(self):
        pred = self.pred(None)
        pred['result']['extractedData']['tripA'] = {'value': 12}
        truth = {'image': 'a.jpg', 'verification_status': 'verified', 'reviewer': 'human',
                 'odometer_present': 'no', 'readable': 'yes', 'trip_a': '12'}
        rows, _ = evaluate([pred], [truth])
        self.assertEqual(rows[0]['outcome'], 'negative_rejected')
        self.assertTrue(rows[0]['parameter_match'])


if __name__ == '__main__': unittest.main()
