import unittest

import numpy as np

from analysis.v3_pipeline import EXPECTED_DIGIT_NAMES
from analysis.v4_primary import ExperimentalConfig, V4DetectorPrimary


class Array:
    def __init__(self, value): self.value = np.asarray(value)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value


class Boxes:
    def __init__(self, boxes, confidence, classes):
        self.xyxy, self.conf, self.cls = Array(boxes), Array(confidence), Array(classes)
    def __len__(self): return len(self.xyxy.value)


class Result:
    def __init__(self, boxes, names): self.boxes, self.names = boxes, names


class Model:
    def __init__(self, names, boxes, confidences, classes):
        self.names, self.boxes, self.confidences, self.classes = names, boxes, confidences, classes
    def predict(self, **kwargs): return [Result(Boxes(self.boxes, self.confidences, self.classes), self.names)]


class Recognition:
    def __init__(self, readings): self.readings, self.index = readings, 0
    def __call__(self, images):
        text, score = self.readings[self.index]; self.index += 1
        return type("R", (), {"txts": [text], "scores": [score]})()


def make(boxes, readings):
    detector = Model({0: "odometer_display"}, boxes, [.9] * len(boxes), [0] * len(boxes))
    digit = Model(EXPECTED_DIGIT_NAMES, [], [], [])
    return V4DetectorPrimary(detector, digit, Recognition(readings),
        ExperimentalConfig("unused.pt", "unused.pt", device="cpu"), "cpu")


class V4PrimaryTests(unittest.TestCase):
    def test_no_detector_output_keeps_all_regions_empty(self):
        p = make([], [("12345", .9)] * 4)
        result = p.analyze(np.full((80, 120, 3), 120, np.uint8))
        self.assertEqual(result["status"], "NO_DETECTION")
        self.assertEqual(result["regions"], [])
        self.assertIsNone(result["selected_candidate"])

    def test_multiple_boxes_preserved_and_both_crops_recognized(self):
        calls = []
        class ByPixel:
            def __call__(self, images):
                crop = images[0]; calls.append(float(crop.mean()))
                text = "00123" if len(calls) <= 4 else "00987"
                return type("R", (), {"txts": [text], "scores": [.9]})()
        detector = Model({0: "odometer_display"}, [[5, 10, 45, 35], [55, 10, 100, 35]], [.9, .8], [0, 0])
        digit = Model(EXPECTED_DIGIT_NAMES, [], [], [])
        p = V4DetectorPrimary(detector, digit, ByPixel(), ExperimentalConfig("a", "b", device="cpu"), "cpu")
        image = np.zeros((60, 110, 3), np.uint8); image[:, 55:] = 200
        result = p.analyze(image)
        self.assertEqual(result["regions_evaluated"], 2)
        self.assertEqual(len(result["detections"]), 2)
        self.assertEqual(len(calls), 8)
        self.assertEqual(result["status"], "REVIEW_REQUIRED")
        self.assertIn("WRONG_REGION", result["diagnostic_failure_categories"])

    def test_all_rotation_details_and_leading_zeroes_survive_conflict(self):
        p = make([[5, 20, 100, 45]], [("00123", .7), ("32100", .99), ("", 0), ("", 0)])
        result = p.analyze(np.full((80, 120, 3), 127, np.uint8))
        self.assertEqual(len(result["rotation_candidates"]), 4)
        self.assertEqual(result["rotation_candidates"][0]["normalized_mileage"], "00123")
        self.assertEqual(result["status"], "REVIEW_REQUIRED")
        self.assertTrue(all("raw_text" in x and "ocr_confidence" in x and "text_row_geometry" in x
                            for x in result["rotation_candidates"]))


if __name__ == "__main__": unittest.main()
