import csv
import json
import unittest
from pathlib import Path
from analysis.acceptance import odometer_decision


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmarks' / 'failed_odometer_batch_22'


class Step3ArtifactTests(unittest.TestCase):
    def test_confirmation_does_not_bypass_public_acceptance_predicates(self):
        v31 = odometer_decision({'value': '28366.3', 'confidence': 0.709, 'level': 'medium', 'requiresReview': False})
        self.assertEqual(v31['reasons'], ['insufficient_confidence'])
        v75 = odometer_decision({'value': '73052', 'confidence': 0.92, 'level': 'high',
                                 'decimalStatus': 'ambiguous', 'digitAgreementUnverified': True,
                                 'requiresReview': True})
        self.assertEqual(v75['reasons'], ['ambiguous_decimal', 'mechanical_digits_unverified', 'manual_review_required'])

    def test_acceptance_rejections_keep_all_three_confirmed_cases(self):
        with (OUT / 'acceptance_rejections.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 22)
        confirmed = {r['image']: r for r in rows if r['confirmed_unapproved']}
        self.assertEqual(set(confirmed), {'V31.jpg', 'V75.jpg', 'V95.jpg'})
        self.assertIn('insufficient_confidence', confirmed['V31.jpg']['decision_reasons'])
        self.assertIn('ambiguous_decimal', confirmed['V75.jpg']['decision_reasons'])
        self.assertIn('mechanical_digits_unverified', confirmed['V95.jpg']['decision_reasons'])
        self.assertTrue(all(r['approved_annotation_hash_match'] == 'False' for r in confirmed.values()))

    def test_review_queue_keeps_proposals_unapproved(self):
        queue = json.loads((OUT / 'step3_review_queue.json').read_text(encoding='utf-8'))
        self.assertEqual(len(queue), 22)
        self.assertEqual([q['priority'] for q in queue], list(range(1, 23)))
        self.assertTrue(all(q['review_status'] == 'needs_review' and q['ground_truth'] is None for q in queue))

    def test_colab_manifest_contains_only_approved_exact_labels(self):
        with (OUT / 'approved_recognition_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 179)
        self.assertTrue(all(r['approved'] == 'True' and r['review_status'] == 'human_verified' for r in rows))
        self.assertTrue(all(r['exact_text'] and r['crop_sha256'] for r in rows))
        self.assertTrue(all(r['source_sha256'] not in {q['sha256'] for q in json.loads((OUT / 'step3_review_queue.json').read_text(encoding='utf-8'))} for r in rows))


if __name__ == '__main__':
    unittest.main()
