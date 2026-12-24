import unittest

import numpy as np

from analysis.v3_pipeline import (
    EXPECTED_DIGIT_NAMES,
    V3Config,
    V3Pipeline,
    normalize_mileage,
    validate_digit_class_mapping,
)


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _Boxes:
    def __init__(self, box, confidence, class_id):
        self.xyxy = _Array(box)
        self.conf = _Array(confidence)
        self.cls = _Array(class_id)

    def __len__(self):
        return len(self.xyxy.value)


class _Result:
    def __init__(self, box, confidence, class_id, names):
        self.boxes = _Boxes(box, confidence, class_id)
        self.names = names


class _Model:
    def __init__(self, names, box, confidence=0.95, class_id=0):
        self.names = names
        self.box = box
        self.confidence = confidence
        self.class_id = class_id

    def predict(self, **kwargs):
        return [_Result(self.box, [self.confidence], [self.class_id], self.names)]


class _RecResult:
    def __init__(self, text, score):
        self.txts = [text]
        self.scores = [score]


class V3PipelineTests(unittest.TestCase):
    def test_normalizer_keeps_zeros_and_decimal(self):
        self.assertEqual(normalize_mileage(" 00020320 km ")["digits"], "00020320")
        self.assertEqual(normalize_mileage("65.1")["digits"], "65.1")
        self.assertEqual(normalize_mileage("679")["value"], 679)

    def test_normalizer_flags_multiple_groups_and_rejects_text(self):
        self.assertEqual(normalize_mileage("000 20320km")["reason"], "multiple_numeric_groups")
        self.assertFalse(normalize_mileage("12X34")["valid"])
        self.assertFalse(normalize_mileage("--")["valid"])

    def test_class_mapping_is_verified(self):
        self.assertEqual(validate_digit_class_mapping(EXPECTED_DIGIT_NAMES), EXPECTED_DIGIT_NAMES)
        with self.assertRaises(ValueError):
            validate_digit_class_mapping({0: "0"})

    def test_pipeline_runs_all_rotations_and_digit_model_stays_diagnostic(self):
        detector = _Model({0: "odometer_display"}, [[5, 5, 55, 35]])
        digits = _Model(EXPECTED_DIGIT_NAMES, [[4, 4, 10, 20]], class_id=2)
        calls = []

        def recognize(images):
            calls.append(images[0].shape)
            return _RecResult("00012", 0.96)

        config = V3Config("detector.pt", "digits.pt")
        pipeline = V3Pipeline(detector, digits, recognize, config, "cpu")
        result = pipeline.analyze(np.zeros((48, 64, 3), dtype=np.uint8))
        self.assertEqual([c["angle"] for c in result["rotation_candidates"]], [0, 90, 180, 270])
        self.assertEqual(len(calls), 4)
        self.assertEqual(result["selected_candidate"], "00012")
        self.assertEqual(result["digit_model_reading"], "1")
        self.assertIn("diagnostic_digit_detector_disagrees_with_rapidocr", result["uncertainty_reasons"])
        self.assertEqual(result["status"], "REVIEW_REQUIRED")

    def test_detector_miss_does_not_invent_reading(self):
        detector = _Model({0: "odometer_display"}, np.empty((0, 4)), confidence=0.0)
        digits = _Model(EXPECTED_DIGIT_NAMES, np.empty((0, 4)), confidence=0.0)
        pipeline = V3Pipeline(detector, digits, lambda images: _RecResult("12345", 0.99),
                              V3Config("detector.pt", "digits.pt"), "cpu")
        result = pipeline.analyze(np.zeros((48, 64, 3), dtype=np.uint8))
        self.assertEqual(result["status"], "NO_DETECTION")
        self.assertIsNone(result["selected_candidate"])


if __name__ == "__main__":
    unittest.main()
