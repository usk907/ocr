import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.v5_ensemble import (V5Ensemble, combine_evidence, should_invoke_v2,
                                  textual_mileage, v2_evidence, v3_completeness)


class _Primary:
    def __init__(self, result): self.result = result
    def analyze(self, _image): return self.result


def _v3(candidate="00123", status="CANDIDATE", **extra):
    result = {"selected_candidate": candidate, "status": status,
              "review_required": status != "CANDIDATE", "selected_angle": 0,
              "detector_confidence": 0.9, "selected_bbox": [10, 10, 90, 50],
              "crop_bounds": [5, 5, 95, 55], "rotation_candidates": [
                  {"angle": 0, "raw_text": candidate or "", "normalized_mileage": candidate,
                   "valid": bool(candidate), "ocr_confidence": .92}],
              "digit_detections": [{"class_id": 2, "bbox": [3, 5, 12, 40]}],
              "digit_model_reading": candidate}
    result.update(extra)
    return result


def _v2(odo=None, trips=(), **extra):
    response = {"status": "SUCCESS" if odo else "REDO", "satisfied": bool(odo),
                "redoRequired": not bool(odo), "candidateParameters": [],
                "extractedData": {}}
    if odo is not None:
        response["extractedData"]["odometer"] = {"field": "odometer", "digits": odo,
                                                   "requiresReview": False, "confidence": .95}
    for field, text in trips:
        response["candidateParameters"].append({"field": field, "digits": text,
                                                "requiresReview": True})
    response.update(extra)
    return response


class V5EnsembleTests(unittest.TestCase):
    def test_textual_normalization_preserves_leading_zeros_and_decimal(self):
        self.assertEqual(textual_mileage("00012.30"), "00012.30")
        self.assertNotEqual(textual_mileage("0012.30"), textual_mileage("12.30"))

    def test_agreement_is_candidate_not_automatic_acceptance(self):
        result = combine_evidence(_v3("00123"), v2_evidence(_v2("00123")),
                                  ["unclear_odo_identity"], 10, 20, (60, 100, 3))
        self.assertEqual(result["decision_category"], "AGREEMENT_CANDIDATE")
        self.assertEqual(result["selected_candidate"], "00123")
        self.assertFalse(result["accepted_as_correct"])
        self.assertTrue(result["review_required"])

    def test_conflicting_decimal_placements_require_review(self):
        result = combine_evidence(_v3("0123.4"), v2_evidence(_v2("012.34")),
                                  ["unclear_odo_identity"], image_shape=(60, 100, 3))
        self.assertEqual(result["decision_category"], "CONFLICT_REVIEW")
        self.assertEqual(result["v2_candidate"], "012.34")
        self.assertEqual(result["v3_candidate"], "0123.4")
        self.assertTrue(result["decimal_evidence"]["decimal_placement_conflict"])
        self.assertIsNone(result["selected_candidate"])
        self.assertIn("decimal_placement_disagreement", result["uncertainty_reasons"][0])

    def test_ambiguous_v2_decimal_status_requires_review_even_when_strings_match(self):
        response = _v2("0123.4")
        response["extractedData"]["odometer"]["decimalStatus"] = "ambiguous"
        response["extractedData"]["odometer"]["decimalPlacementConfidence"] = 0.51
        result = combine_evidence(_v3("0123.4"), v2_evidence(response),
                                  ["unclear_odo_identity"], image_shape=(60, 100, 3))
        self.assertEqual(result["decision_category"], "CONFLICT_REVIEW")
        self.assertTrue(result["decimal_evidence"]["review_required"])
        self.assertFalse(result["accepted_as_correct"])

    def test_missing_fractional_digit_is_a_decimal_conflict(self):
        response = _v2("02618.5")
        response["extractedData"]["odometer"]["decimalStatus"] = "decimal"
        response["extractedData"]["odometer"]["decimalPlacementConfidence"] = 0.95
        result = combine_evidence(_v3("02618"), v2_evidence(response),
                                  ["unclear_odo_identity"], image_shape=(60, 100, 3))
        self.assertEqual(result["decision_category"], "CONFLICT_REVIEW")
        self.assertTrue(result["decimal_evidence"]["decimal_placement_conflict"])
        self.assertIsNone(result["selected_candidate"])

    def test_internal_v2_precision_warning_is_preserved_as_decimal_uncertainty(self):
        response = {"status": "SUCCESS", "redoRequired": False,
                    "extractedData": {"odometer": {"digits": "47895", "requiresReview": False}}}
        internal = {"parameters": {"odometer": {"field": "odometer", "digits": "47895",
                    "requiresReview": False, "identitySupported": True,
                    "confidenceEvidence": {"mechanicalPrecisionUnverified": True}}},
                    "candidateParameters": [], "dashboardType": "analog_dial_possible"}
        secondary = v2_evidence(response, [], internal)
        result = combine_evidence(_v3("47895"), secondary, ["unclear_odo_identity"],
                                  image_shape=(60, 100, 3))
        self.assertTrue(result["decimal_evidence"]["v2_mechanical_precision_unverified"])
        self.assertTrue(result["decimal_evidence"]["review_required"])
        self.assertEqual(result["decision_category"], "CONFLICT_REVIEW")

    def test_public_v2_candidate_remains_authoritative_over_internal_semantic_candidates(self):
        response = {"status": "REDO", "redoRequired": True,
                    "candidateParameters": [{"field": "odometer", "digits": "142574",
                                             "decimalStatus": "whole", "requiresReview": True}],
                    "extractedData": {}}
        internal = {"candidateParameters": [{"field": "odometer", "digits": "14257",
                                              "mechanicalPrecisionUnverified": True}],
                    "parameters": {}}
        evidence = v2_evidence(response, [], internal)
        self.assertEqual(evidence["odometer_candidate"]["mileage_text"], "142574")
        self.assertEqual(evidence["odometer_candidate"]["source"], "v2_public_candidate")
        self.assertIn("14257", [c["mileage_text"] for c in evidence["all_candidates"]])
        result = combine_evidence(_v3("14257"), evidence, ["unclear_odo_identity"],
                                  image_shape=(60, 100, 3))
        self.assertTrue(result["decimal_evidence"]["v2_mechanical_precision_unverified"])
        self.assertEqual(result["decision_category"], "CONFLICT_REVIEW")

    def test_matching_trip_value_is_identity_conflict_not_agreement(self):
        result = combine_evidence(_v3("00123"), v2_evidence(_v2("00123", [("tripA", "00123")])),
                                  ["unclear_odo_identity"], image_shape=(60, 100, 3))
        self.assertEqual(result["decision_category"], "IDENTITY_CONFLICT")
        self.assertTrue(result["review_required"])

    def test_missing_detection_can_yield_v2_only_candidate(self):
        primary = _v3(None, "NO_DETECTION", selected_bbox=None, crop_bounds=None,
                      detector_confidence=None, rotation_candidates=[], digit_detections=[],
                      digit_model_reading=None)
        complete = v3_completeness(primary, (60, 100, 3))
        reasons = should_invoke_v2(primary, complete)
        result = combine_evidence(primary, v2_evidence(_v2("00077")), reasons,
                                  image_shape=(60, 100, 3))
        self.assertIn("no_display_detection", reasons)
        self.assertEqual(result["decision_category"], "V2_ONLY_CANDIDATE")

    def test_incomplete_crop_and_rotation_conflict_are_fallback_reasons(self):
        primary = _v3("0123", "REVIEW_REQUIRED", selected_bbox=[0, 2, 98, 58],
                      rotation_candidates=[
                          {"valid": True, "normalized_mileage": "0123"},
                          {"valid": True, "normalized_mileage": "012.3"}],
                      digit_model_reading="23")
        reasons = should_invoke_v2(primary, v3_completeness(primary, (60, 100, 3)))
        self.assertIn("conflicting_rotation_readings", reasons)
        self.assertIn("incomplete_digit_row_or_crop_evidence", reasons)

    def test_fallback_exception_is_retained_and_does_not_override_v3(self):
        def fail(_image): raise TimeoutError("V2 timed out")
        result = V5Ensemble(_Primary(_v3("00123")), fail).analyze(np.zeros((60, 100, 3), dtype=np.uint8))
        self.assertTrue(result["v2_invoked"])
        self.assertIn("TimeoutError", result["v2_error"])
        self.assertEqual(result["decision_category"], "V3_ONLY_CANDIDATE")
        self.assertFalse(result["accepted_as_correct"])

    def test_no_reading_category(self):
        primary = _v3(None, "NO_VALID_READING", rotation_candidates=[], digit_detections=[])
        result = combine_evidence(primary, v2_evidence(_v2()), ["no_valid_v3_reading"], image_shape=(60, 100, 3))
        self.assertEqual(result["decision_category"], "NO_READING")

    def test_review_status_without_selected_value_still_triggers_v2(self):
        primary = _v3(None, "REVIEW_REQUIRED", rotation_candidates=[], digit_detections=[])
        reasons = should_invoke_v2(primary, v3_completeness(primary, (60, 100, 3)))
        self.assertIn("no_valid_v3_reading", reasons)


if __name__ == "__main__":
    unittest.main()
