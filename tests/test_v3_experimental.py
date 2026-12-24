import unittest

import numpy as np

from analysis.v3_experimental import ExperimentalConfig, ExperimentalV3Pipeline
from analysis.v3_pipeline import EXPECTED_DIGIT_NAMES


class Array:
    def __init__(self, value): self.value = np.asarray(value)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value


class Boxes:
    def __init__(self, bboxes, confs, classes):
        self.xyxy, self.conf, self.cls = Array(bboxes), Array(confs), Array(classes)
    def __len__(self): return len(self.xyxy.value)


class Result:
    def __init__(self, boxes, names): self.boxes, self.names = boxes, names


class Model:
    def __init__(self, names, boxes, confs=None, classes=None):
        self.names = names
        self.boxes = np.asarray(boxes, dtype=float).reshape((-1, 4))
        self.confs = confs if confs is not None else [0.9] * len(self.boxes)
        self.classes = classes if classes is not None else [0] * len(self.boxes)
        self.calls = 0
    def predict(self, **kwargs):
        self.calls += 1
        return [Result(Boxes(self.boxes, self.confs, self.classes), self.names)]


class Rec:
    def __init__(self, answers): self.answers, self.calls = answers, 0
    def __call__(self, images):
        answer = self.answers[self.calls]
        self.calls += 1
        return type("RecResult", (), {"txts": [answer[0]], "scores": [answer[1]]})()


def pipeline(boxes, recognizer, image=None):
    detector = Model({0: "odometer_display"}, boxes, [0.9] * len(boxes))
    digit = Model(EXPECTED_DIGIT_NAMES, [], [], [])
    config = ExperimentalConfig("unused-detector.pt", "unused-digits.pt", max_regions=5)
    obj = ExperimentalV3Pipeline(detector, digit, recognizer, config, "cpu")
    return obj, obj.analyze(image if image is not None else np.full((80, 120, 3), 125, np.uint8))


class ExperimentalV3Tests(unittest.TestCase):
    def test_conflicting_rotations_are_reviewed_not_confidence_accepted(self):
        rec = Rec([("12345", .71), ("54321", .99), ("", 0), ("", 0)])
        _, result = pipeline([[10, 20, 100, 45]], rec)
        self.assertEqual(result["status"], "REVIEW_REQUIRED")
        self.assertEqual(result["selected_candidate"], "12345")
        self.assertEqual(len(result["rotation_candidates"]), 4)
        self.assertIn("ROTATION_CONFLICT", result["diagnostic_failure_categories"])
        self.assertNotEqual(result["selected_candidate"], "54321")

    def test_shorter_substring_does_not_win_on_higher_confidence(self):
        rec = Rec([("12345", .72), ("2345", .99), ("", 0), ("", 0)])
        _, result = pipeline([[10, 20, 100, 45]], rec)
        self.assertEqual(result["selected_candidate"], "12345")
        self.assertEqual(result["status"], "POSSIBLE_TRUNCATION")
        self.assertIn("OCR_TRUNCATED", result["diagnostic_failure_categories"])

    def test_multiple_display_boxes_are_all_evaluated(self):
        image = np.zeros((60, 100, 3), np.uint8)
        image[5:30, 5:40] = 40
        image[5:30, 50:95] = 200
        class PixelRec:
            def __init__(self): self.calls = 0
            def __call__(self, images):
                crop = images[0]
                text = "11111" if float(crop.mean()) < 100 else "22222"
                self.calls += 1
                return type("R", (), {"txts": [text], "scores": [.9]})()
        obj, result = pipeline([[4, 4, 41, 31], [49, 4, 96, 31]], PixelRec(), image)
        self.assertEqual(result["regions_evaluated"], 2)
        self.assertEqual(len(result["regions"]), 2)
        self.assertEqual(result["status"], "REVIEW_REQUIRED")
        self.assertIn("WRONG_REGION", result["diagnostic_failure_categories"])
        self.assertEqual(result["detection_count"], 2)

    def test_no_detections_returns_no_reading(self):
        rec = Rec([("12345", .99)])
        _, result = pipeline([], rec)
        self.assertEqual(result["status"], "NO_DETECTION")
        self.assertIsNone(result["selected_candidate"])
        self.assertEqual(result["regions"], [])

    def test_unreadable_crop_gets_only_diagnostic_source_label(self):
        rec = Rec([("", 0), ("", 0), ("", 0), ("", 0)])
        image = np.zeros((80, 120, 3), np.uint8)
        _, result = pipeline([[20, 20, 90, 50]], rec, image)
        self.assertEqual(result["status"], "NO_VALID_READING")
        self.assertIn("SOURCE_UNREADABLE", result["diagnostic_failure_categories"])
        self.assertIn("SOURCE_UNREADABLE", result["category_evidence"])

    def test_crop_diagnostics_are_signals_not_verified_failure_labels(self):
        rec = Rec([("00123", .9)] * 4)
        _, result = pipeline([[0, 20, 110, 45]], rec)
        diag = result["crop_diagnostics"]
        self.assertIn("source_edge_clipped", diag)
        self.assertIn("text_coverage", diag)
        self.assertIn("potential_missing_leading_digits", diag)
        self.assertTrue(result["review_required"])


if __name__ == "__main__":
    unittest.main()
