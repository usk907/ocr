import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import main
from analysis.decimal_wheel import analyze_decimal_wheel
from analysis.validation import confirm, finalize, format_response, refine_candidates
from parsers.odometer import parse_odometer


def _make_drum_image(
    digits: str,
    last_white_bg: bool = False,
    gray_last_bg: int = 232,
    blur_ksize: int = 0,
    brightness_scale: float = 1.0,
    brightness_offset: int = 0,
    grayscale_mode: bool = False,
    rotate_code: int = -1,
):
    """Render a realistic 6-wheel mechanical drum test image + OCR quad box."""
    w, h = 240, 80
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    x0, y0, bw, bh = 30, 22, 180, 34
    cw = bw / 6.0

    # Housing border
    cv2.rectangle(img, (x0 - 2, y0 - 2), (x0 + bw + 2, y0 + bh + 2), (45, 45, 45), 1)
    for i, ch in enumerate(digits):
        cx1 = int(round(x0 + i * cw))
        cx2 = int(round(x0 + (i + 1) * cw))
        is_last = i == len(digits) - 1
        if is_last and last_white_bg:
            bg = (gray_last_bg, gray_last_bg, max(180, gray_last_bg - 10))
            fg = (25, 25, 25)
        else:
            bg = (18, 18, 18)
            fg = (235, 235, 235)
        cv2.rectangle(img, (cx1 + 1, y0 + 1), (cx2 - 1, y0 + bh - 1), bg, -1)
        if i > 0:
            cv2.line(img, (cx1, y0), (cx1, y0 + bh), (65, 65, 65), 1)
        cv2.putText(
            img,
            ch,
            (cx1 + 6, y0 + bh - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            fg,
            2,
            cv2.LINE_AA,
        )

    if blur_ksize and blur_ksize >= 3:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    if brightness_scale != 1.0 or brightness_offset != 0:
        img = np.clip(img.astype(np.float32) * brightness_scale + brightness_offset, 0, 255).astype(np.uint8)
    if grayscale_mode:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    box = [[float(x0), float(y0)], [float(x0 + bw), float(y0)], [float(x0 + bw), float(y0 + bh)], [float(x0), float(y0 + bh)]]
    if rotate_code != -1:
        # Transform image and quad box by 90 deg CW
        rot = cv2.rotate(img, rotate_code)
        if rotate_code == cv2.ROTATE_90_CLOCKWISE:
            new_box = [[float(h - 1 - pt[1]), float(pt[0])] for pt in box]
        elif rotate_code == cv2.ROTATE_180:
            new_box = [[float(w - 1 - pt[0]), float(h - 1 - pt[1])] for pt in box]
        else:
            new_box = [[float(pt[1]), float(w - 1 - pt[0])] for pt in box]
        return rot, new_box
    return img, box


def _speedo_ticks(extra=()):
    ticks = [
        {"text": "20", "confidence": 0.99, "box": [[5, 10], [20, 10], [20, 25], [5, 25]]},
        {"text": "60", "confidence": 0.99, "box": [[5, 30], [20, 30], [20, 45], [5, 45]]},
        {"text": "120", "confidence": 0.99, "box": [[210, 30], [235, 30], [235, 45], [210, 45]]},
    ]
    ticks.extend(extra)
    return ticks


class DecimalWheelTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def test_mechanical_without_decimal_wheel_preserves_integer(self):
        img, box = _make_drum_image("144969", last_white_bg=False)
        res = parse_odometer(
            _speedo_ticks([{"text": "144969", "confidence": 0.99, "box": box}]),
            image=img,
        )
        odo = res["odometer"]
        self.assertEqual(odo["value"], 144969)
        self.assertEqual(odo["decimalStatus"], "whole")
        self.assertEqual(odo["level"], "high")
        self.assertFalse(odo["requiresReview"])

    def test_mechanical_with_decimal_wheel_divides_by_10(self):
        img, box = _make_drum_image("277224", last_white_bg=True)
        res = parse_odometer(
            _speedo_ticks([{"text": "277224", "confidence": 0.98, "box": box}]),
            image=img,
        )
        odo = res["odometer"]
        self.assertEqual(odo["value"], 27722.4)
        self.assertEqual(odo["decimalStatus"], "decimal")
        self.assertEqual(odo["level"], "high")
        self.assertFalse(odo["requiresReview"])

    def test_digital_integer_and_decimal_preserved(self):
        res_int = parse_odometer([
            {"text": "ODO 3126 km", "confidence": 0.98, "box": [[20, 20], [160, 20], [160, 50], [20, 50]]},
        ])
        self.assertEqual(res_int["odometer"]["value"], 3126)
        self.assertEqual(res_int["odometer"]["level"], "high")

        res_dec = parse_odometer([
            {"text": "ODO 12345.6 km", "confidence": 0.98, "box": [[20, 20], [180, 20], [180, 50], [20, 50]]},
        ])
        self.assertEqual(res_dec["odometer"]["value"], 12345.6)
        self.assertEqual(res_dec["odometer"]["level"], "high")

    def test_leading_zeros_whole_number_confirmed(self):
        img, box = _make_drum_image("001234", last_white_bg=False)
        res = parse_odometer(
            [{"text": "001234", "confidence": 0.98, "box": box}],
            image=img,
        )
        self.assertEqual(res["odometer"]["value"], 1234)
        self.assertEqual(res["odometer"]["decimalStatus"], "whole")
        self.assertFalse(res["odometer"]["requiresReview"])

    def test_separate_trip_meter_and_odometer_selection(self):
        img, box = _make_drum_image("144969", last_white_bg=False)
        res = parse_odometer(
            _speedo_ticks([
                {"text": "144969", "confidence": 0.99, "box": box},
                {"text": "TRIP 245.8 km", "confidence": 0.96, "box": [[40, 62], [180, 62], [180, 78], [40, 78]]},
            ]),
            image=img,
        )
        self.assertEqual(res["odometer"]["value"], 144969)
        self.assertEqual(res["trip"]["value"], 245.8)

    def test_ambiguous_decimal_wheel_never_high_confidence_and_triggers_redo(self):
        # Moderate gray tint / washed contrast that falls in the ambiguous score band
        img, box = _make_drum_image("123456", last_white_bg=True, gray_last_bg=92)
        dw = analyze_decimal_wheel(img, box, num_digits=6)
        self.assertIn(dw["status"], ("ambiguous", "whole"))
        # Force explicit ambiguous wheel via borderline uniform gradient or direct mock on /analyze
        with patch.object(
            main,
            "run_best_pass",
            return_value=(
                _speedo_ticks([{"text": "123456", "confidence": 0.99, "box": box}]),
                parse_odometer(_speedo_ticks([{"text": "123456", "confidence": 0.99, "box": box}]), image=None),
                "original",
            ),
        ):
            _, encoded = cv2.imencode(".png", img)
            resp = self.client.post("/analyze", files={"file": ("ambig.png", encoded.tobytes())}).json()
        self.assertEqual(resp["status"], "redo")
        self.assertTrue(resp["redoRequired"])
        self.assertIsNone(resp["extractedData"]["odometer"])
        self.assertEqual(resp["candidateParameters"][0]["decimalStatus"], "ambiguous")
        self.assertTrue(resp["candidateParameters"][0]["requiresReview"])
        self.assertEqual(resp["candidateParameters"][0]["level"], "low")

    def test_rotated_low_light_grayscale_and_overexposed_variations(self):
        img_rot, box_rot = _make_drum_image("277224", last_white_bg=True, rotate_code=cv2.ROTATE_90_CLOCKWISE)
        self.assertEqual(analyze_decimal_wheel(img_rot, box_rot, num_digits=6)["status"], "decimal")

        img_dark, box_dark = _make_drum_image("277224", last_white_bg=True, brightness_scale=0.35)
        self.assertEqual(analyze_decimal_wheel(img_dark, box_dark, num_digits=6)["status"], "decimal")

        img_gray, box_gray = _make_drum_image("144969", last_white_bg=False, grayscale_mode=True)
        self.assertEqual(analyze_decimal_wheel(img_gray, box_gray, num_digits=6)["status"], "whole")

        # Heavily overexposed + blurred: must not falsely promote as high-confidence /10
        img_glare, box_glare = _make_drum_image(
            "123456", last_white_bg=True, gray_last_bg=200, blur_ksize=9, brightness_offset=180
        )
        dw_glare = analyze_decimal_wheel(img_glare, box_glare, num_digits=6)
        self.assertNotEqual(dw_glare["status"], "decimal")

    def test_v2_refine_candidates_applies_visual_decimal_check(self):
        img_whole, box_whole = _make_drum_image("144969", last_white_bg=False)
        raw = [
            {"text": "144969", "confidence": 0.99, "originalBox": box_whole, "sourcePass": "original", "orientation": "original"},
        ]
        groups = [{"groupId": "g1", "rawIndices": [0], "detectionCount": 1, "hasConflict": False}]
        cands = [{
            "field": "odometer",
            "value": 144969,
            "digits": "144969",
            "unit": None,
            "recognitionScore": 0.99,
            "meanRecognitionScore": 0.99,
            "confidence": 0.72,
            "level": "medium",
            "passCount": 1,
            "uprightPassCount": 1,
            "orientationSupportCount": 1,
            "reliablePassCount": 1,
            "dominantOrientation": "original",
            "orientations": {"original": 1},
            "identity": "numeric_only",
            "identitySupported": False,
            "mechanicalPrecisionUnverified": True,
            "unresolvedConflict": False,
            "hasConflict": False,
            "hasUnclippedConflict": False,
            "resolvedAlternatives": [],
            "displaySupported": True,
            "groupId": "g1",
            "rawIndices": [0],
            "suppressed": False,
        }]
        refine_candidates(cands, raw=raw, groups=groups, dashboard_type="analog_dial_possible", image=img_whole)
        self.assertEqual(cands[0]["value"], 144969)
        self.assertEqual(cands[0]["decimalStatus"], "whole")
        self.assertEqual(cands[0]["level"], "high")
        self.assertFalse(cands[0]["requiresReview"])

        # Same candidate with decimal white-wheel image -> converts to 14496.9
        img_dec, box_dec = _make_drum_image("277224", last_white_bg=True)
        raw_dec = [{"text": "277224", "confidence": 0.98, "originalBox": box_dec, "sourcePass": "original", "orientation": "original"}]
        cands_dec = [dict(cands[0], value=277224, digits="277224", recognitionScore=0.98, meanRecognitionScore=0.98)]
        refine_candidates(cands_dec, raw=raw_dec, groups=groups, dashboard_type="analog_dial_possible", image=img_dec)
        self.assertEqual(cands_dec[0]["value"], 27722.4)
        self.assertEqual(cands_dec[0]["decimalStatus"], "decimal")
        self.assertEqual(cands_dec[0]["level"], "high")

    def test_real_reference_dataset_image_0415_visual_decimal(self):
        path = r"C:\Users\kusha\ocr\dataset\raw_images\odo_0415.jpg"
        if not os.path.exists(path):
            self.skipTest("dataset/raw_images/odo_0415.jpg not present")
        with open(path, "rb") as f:
            resp = self.client.post("/analyze", files={"file": ("odo_0415.jpg", f.read())}).json()
        self.assertEqual(resp["status"], "success")
        self.assertFalse(resp["redoRequired"])
        self.assertEqual(resp["extractedData"]["odometer"]["value"], 27722.4)
        self.assertEqual(resp["extractedData"]["odometer"]["decimalStatus"], "decimal")
        self.assertEqual(resp["extractedData"]["odometer"]["level"], "high")


if __name__ == "__main__":
    unittest.main()
