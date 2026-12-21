import hashlib
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from analysis.reliability import Trial, validate, experimental_selection
from analysis.supporting_wheels import supporting_wheels, wheel_session
from parsers.odometer import parse_odometer


def trial(text, family="full", orientation=0):
    detections = [{"text": text, "confidence": .98,
                   "box": [[10, 10], [150, 10], [150, 40], [10, 40]]}]
    evidence = {}
    fields = parse_odometer(detections, evidence=evidence)
    return Trial(text, family, detections, fields, evidence, orientation)


class AcceptanceSafeguards(unittest.TestCase):
    def test_ambiguous_parent_cannot_be_erased_by_clean_crop(self):
        parent, crop = trial("234571"), trial("234571", "region")
        parent.pick.update(suspected_noisy=True, decimal_status="ambiguous")
        crop.evidence["linked"] = True
        crop.odo.update(confidence=.97, level="high", requiresReview=False)
        validate(crop, [parent, crop])
        self.assertTrue(crop.odo["requiresReview"])
        self.assertEqual(crop.value, 234571)
        self.assertTrue(crop.evidence["acceptance_blockers"]["ambiguous_parent"])

    def test_zero_final_wheel_and_short_integer_are_not_independent_confirmation(self):
        shorter, wheel = trial("23457"), trial("234570")
        wheel.fields["odometer"].update(value=23457, confidence=.97, ocrConfidence=.98,
                                        requiresReview=False, level="high")
        wheel.pick.update(analog_tenths=True, is_decimal=True, value=23457)
        validate(wheel, [shorter, wheel])
        self.assertTrue(wheel.odo["requiresReview"])
        self.assertEqual(wheel.value, 23457)
        self.assertTrue(wheel.evidence["acceptance_blockers"]["zero_wheel_conflict"])

    def test_clean_labeled_reading_retains_automatic_eligibility(self):
        t = trial("ODO 23457 km")
        validate(t, [t, t])
        self.assertFalse(t.odo.get("requiresReview", False))
        self.assertNotIn("acceptance_blockers", t.evidence)


class WheelSupportTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((50, 180, 3), 120, np.uint8)
        self.cells = [(i*30, (i+1)*30, {}) for i in range(6)]

    def test_ineligible_calls_do_not_initialize_model(self):
        with patch("analysis.supporting_wheels.wheel_session") as session:
            self.assertEqual(supporting_wheels(self.image, 6)["status"], "ineligible")
            self.assertEqual(supporting_wheels(self.image, 4, True)["status"], "ineligible")
            session.assert_not_called()

    def test_cache_reuses_batch_and_keeps_competing_positions(self):
        logits = np.full((6, 100), -10., np.float32)
        logits[:, 20] = 10.
        model = Mock()
        model.run.return_value = [logits]
        cache = {}
        with (patch("analysis.adaptive_reconstruction._layout", return_value=(self.cells, (0, 0, 180, 50))),
              patch("analysis.supporting_wheels.wheel_session", return_value=model)):
            a = supporting_wheels(self.image, 6, True, cache)
            b = supporting_wheels(self.image, 6, True, cache)
        self.assertEqual(a["digits"], "222222")
        self.assertTrue(b["cacheHit"])
        self.assertEqual(model.run.call_count, 1)
        self.assertEqual(model.run.call_args.args[1]["context"].shape, (6, 1, 48, 64))
        self.assertEqual(len(a["alternatives"]), 6)
        self.assertIn("weightSha256", a)

    def test_request_budget_prevents_fourth_evaluation(self):
        with patch("analysis.supporting_wheels.wheel_session") as model:
            self.assertEqual(supporting_wheels(self.image, 6, True, {"_wheel_calls":3})["status"],
                             "budget_exhausted")
            model.assert_not_called()

    def test_bad_model_is_isolated(self):
        with (patch("analysis.adaptive_reconstruction._layout", return_value=(self.cells, (0, 0, 180, 50))),
              patch("analysis.supporting_wheels.wheel_session", side_effect=RuntimeError("failed session"))):
            result = supporting_wheels(self.image, 6, True)
        self.assertEqual(result["status"], "error")
        self.assertIn("failed session", result["error"])

    def test_lazy_model_session_is_reused_with_bounded_threads(self):
        fake_file = Mock()
        fake_file.read_bytes.return_value = b"model"
        wheel_session.cache_clear()
        try:
            with (patch("analysis.supporting_wheels.WEIGHTS", fake_file),
                  patch("analysis.supporting_wheels.WEIGHT_SHA256", hashlib.sha256(b"model").hexdigest()),
                  patch("analysis.supporting_wheels.ort.InferenceSession") as initialize):
                self.assertIs(wheel_session(), wheel_session())
                self.assertEqual(initialize.call_count, 1)
                options = initialize.call_args.kwargs["sess_options"]
                self.assertEqual(options.intra_op_num_threads, 2)
                self.assertEqual(options.inter_op_num_threads, 1)
        finally:
            wheel_session.cache_clear()

    def test_unexpected_weight_hash_prevents_execution(self):
        fake_file = Mock()
        fake_file.read_bytes.return_value = b"untrusted"
        wheel_session.cache_clear()
        with patch("analysis.supporting_wheels.WEIGHTS", fake_file):
            with self.assertRaises(ValueError):
                wheel_session()
        wheel_session.cache_clear()


class ExperimentalRecoveryTests(unittest.TestCase):
    def test_flag_off_preserves_legacy_selection(self):
        best = trial("23457")
        with patch.dict(os.environ, {"OCR_EXPERIMENTAL_RANKING":"0"}):
            actual = experimental_selection(best, [best], None, None, None, Mock())
        self.assertIs(best, actual)

    def test_complete_prefix_needs_crop_recognition_and_retains_review(self):
        longer, shorter = trial("234567"), trial("34567", "adaptive")
        longer.evidence["dial"] = shorter.evidence["dial"] = False
        crop = np.full((50, 180, 3), 150, np.uint8)
        with (patch.dict(os.environ, {"OCR_EXPERIMENTAL_RANKING":"1"}),
              patch("analysis.reliability.rectify_candidate", return_value=crop)):
            actual = experimental_selection(shorter, [longer, shorter], lambda _:crop,
                                             None, None,
                                             lambda _:SimpleNamespace(txts=["234567m"], scores=[.98]))
        self.assertEqual(actual.value, 234567)
        self.assertTrue(actual.odo["requiresReview"])
        self.assertEqual(actual.provenance["coordinate_space"], "crop_local")
        self.assertEqual(actual.provenance["transformations"]["matrix_status"], "not_retained")

    def test_disagreement_cannot_promote_longer_candidate(self):
        longer, shorter = trial("234567"), trial("34567", "adaptive")
        longer.evidence["dial"] = shorter.evidence["dial"] = False
        crop = np.full((50, 180, 3), 150, np.uint8)
        with (patch.dict(os.environ, {"OCR_EXPERIMENTAL_RANKING":"1"}),
              patch("analysis.reliability.rectify_candidate", return_value=crop)):
            actual = experimental_selection(shorter, [longer, shorter], lambda _:crop, None, None,
                                             lambda _:SimpleNamespace(txts=["999999"], scores=[.99]))
        self.assertIs(actual, shorter)

    def test_failed_crop_parse_keeps_existing_reading(self):
        longer, shorter = trial("234567"), trial("34567", "adaptive")
        longer.evidence["dial"] = shorter.evidence["dial"] = False
        crop = np.full((50, 180, 3), 150, np.uint8)
        with (patch.dict(os.environ, {"OCR_EXPERIMENTAL_RANKING":"1"}),
              patch("analysis.reliability.rectify_candidate", return_value=crop),
              patch("analysis.reliability.recovered_trial", return_value=SimpleNamespace(value=None))):
            actual = experimental_selection(shorter, [longer, shorter], lambda _:crop, None, None,
                                             lambda _:SimpleNamespace(txts=["234567"], scores=[.99]))
        self.assertIs(actual, shorter)

