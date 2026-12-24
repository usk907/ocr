import unittest

from analysis.hybrid_v4 import HybridV4Pipeline


class Primary:
    def __init__(self, result): self.result = result
    def analyze(self, image): return self.result


def response(candidate=None, text=True):
    params = [] if candidate is None else [{"field": "odometer", "digits": candidate, "value": int(candidate)}]
    return {"candidateParameters": params, "allDetectedData": [{"text": candidate}] if text and candidate else []}


class HybridV4Tests(unittest.TestCase):
    def test_no_detector_output_triggers_fallback_without_override(self):
        calls = []
        p = Primary({"status": "NO_DETECTION", "selected_candidate": None, "review_required": True})
        v4 = HybridV4Pipeline(p, lambda image, context: (calls.append(context) or response("00123")))
        result = v4.analyze(object(), {"image": "a.jpg"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["fallback"]["relation"], "additional_evidence")
        self.assertEqual(result["selected_candidate"], None)
        self.assertEqual(result["fallback"]["candidate"], "00123")

    def test_wrong_or_incomplete_crop_triggers_fallback(self):
        p = Primary({"status": "CANDIDATE", "selected_candidate": "12345", "review_required": True,
                     "diagnostic_failure_categories": ["CROP_TRUNCATED"]})
        result = HybridV4Pipeline(p, lambda *_: response("12345")).analyze(object())
        self.assertIn("suspicious_or_incomplete_crop", result["fallback"]["invocation_reasons"])
        self.assertEqual(result["fallback"]["relation"], "agrees")

    def test_different_full_image_candidate_is_conflict_not_override(self):
        p = Primary({"status": "REVIEW_REQUIRED", "selected_candidate": "11111", "review_required": True,
                     "diagnostic_failure_categories": ["ROTATION_CONFLICT"]})
        result = HybridV4Pipeline(p, lambda *_: response("22222")).analyze(object())
        self.assertEqual(result["fallback"]["relation"], "conflicts")
        self.assertEqual(result["selected_candidate"], "11111")
        self.assertEqual(result["status"], "REVIEW_REQUIRED")

    def test_fallback_with_no_text_is_recorded(self):
        p = Primary({"status": "NO_VALID_READING", "selected_candidate": None, "review_required": True})
        result = HybridV4Pipeline(p, lambda *_: response(None, text=False)).analyze(object())
        self.assertEqual(result["fallback"]["relation"], "no_text")
        self.assertIsNone(result["fallback"]["candidate"])

    def test_rotation_conflict_triggers_fallback(self):
        p = Primary({"status": "REVIEW_REQUIRED", "selected_candidate": "12345", "review_required": True,
                     "diagnostic_failure_categories": ["ROTATION_CONFLICT"]})
        result = HybridV4Pipeline(p, lambda *_: response("12345")).analyze(object())
        self.assertIn("credible_rotation_conflict", result["fallback"]["invocation_reasons"])

    def test_legacy_semantic_orientation_is_recorded_separately(self):
        p = Primary({"status": "REVIEW_REQUIRED", "selected_candidate": "12345", "selected_angle": 0,
                     "review_required": True, "diagnostic_failure_categories": ["ROTATION_CONFLICT"]})
        legacy = response("12345")
        legacy["passUsed"] = "rotated_180"
        result = HybridV4Pipeline(p, lambda *_: legacy).analyze(object())
        self.assertEqual(result["fallback"]["legacy_orientation_angle"], 180)
        self.assertEqual(result["fallback"]["orientation_relation"], "conflicts")

    def test_timeout_and_recoverable_exception_are_recorded(self):
        p = Primary({"status": "NO_DETECTION", "selected_candidate": None, "review_required": True})
        timed = HybridV4Pipeline(p, lambda *_: (_ for _ in ()).throw(TimeoutError("expired"))).analyze(object())
        errored = HybridV4Pipeline(p, lambda *_: (_ for _ in ()).throw(ValueError("temporary"))).analyze(object())
        self.assertEqual(timed["fallback"]["relation"], "timeout")
        self.assertEqual(errored["fallback"]["relation"], "recoverable_error")
        self.assertTrue(timed["review_required"])
        self.assertTrue(errored["review_required"])


if __name__ == "__main__":
    unittest.main()
