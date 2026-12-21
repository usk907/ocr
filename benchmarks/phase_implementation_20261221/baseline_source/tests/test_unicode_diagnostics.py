import io
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np

from analysis.diagnostics import diagnostic_print
import analysis.cropped_odometer as cropped_odometer
from analysis.reliability import Trial, region_trials, rectify_candidate
from parsers.odometer import parse_odometer


class DiagnosticEncodingTests(unittest.TestCase):
    def test_region_trial_unicode_text_is_safe_on_cp1252_stream(self):
        detection = {
            "text": "123456",
            "confidence": 0.98,
            "box": [[10, 10], [130, 10], [130, 30], [10, 30]],
        }
        evidence = {}
        fields = parse_odometer([detection], evidence=evidence)
        trial = Trial("unicode", "full", [detection], fields, evidence, 0)
        image = np.zeros((60, 180, 3), dtype=np.uint8)
        output_buffer = io.BytesIO()
        cp1252_stdout = io.TextIOWrapper(
            output_buffer, encoding="cp1252", errors="strict", write_through=True
        )

        try:
            with redirect_stdout(cp1252_stdout):
                region_trials(
                    [trial],
                    lambda _orientation: image,
                    lambda images: SimpleNamespace(
                        txts=["目"] * len(images), scores=[0.99] * len(images)
                    ),
                )
            cp1252_stdout.flush()
            diagnostic = output_buffer.getvalue().decode("cp1252")
        finally:
            cp1252_stdout.detach()

        self.assertIn(r"\u76ee", diagnostic)
        self.assertEqual(trial.value, 123456)

    def test_unsupported_unicode_is_escaped_without_changing_recognition_text(self):
        output_buffer = io.BytesIO()
        stream = io.TextIOWrapper(output_buffer, encoding="cp1252", errors="strict")
        try:
            diagnostic_print("recognized=目", file=stream, flush=True)
            output = output_buffer.getvalue().decode("cp1252")
        finally:
            stream.detach()
        self.assertEqual(output.rstrip("\r\n"), r"recognized=\u76ee")

    def test_unrelated_stream_errors_are_not_suppressed(self):
        class BrokenStream:
            encoding = "cp1252"

            def write(self, _text):
                raise OSError("disk full")

        with self.assertRaisesRegex(OSError, "disk full"):
            diagnostic_print("plain diagnostic", file=BrokenStream())


class RotatedCandidateRectificationTests(unittest.TestCase):
    def test_vertical_ocr_box_is_rectified_to_horizontal_display_window(self):
        frame = np.zeros((612, 816, 3), dtype=np.uint8)
        candidate = {
            "digits": 6,
            "box": [[418, 185], [452, 182], [466, 315], [432, 318]],
        }
        crop = rectify_candidate(frame, candidate)
        self.assertIsNotNone(crop)
        self.assertEqual(crop.shape[0], 96)
        self.assertGreater(crop.shape[1], crop.shape[0] * 1.7)

    def test_short_vertical_token_is_not_rectified_as_odometer_window(self):
        frame = np.zeros((612, 816, 3), dtype=np.uint8)
        candidate = {
            "digits": 4,
            "box": [[418, 185], [452, 182], [466, 315], [432, 318]],
        }
        self.assertIsNone(rectify_candidate(frame, candidate))

    def test_cropped_diagnostic_transform_is_defined(self):
        from unittest.mock import patch

        image = np.zeros((80, 140, 3), dtype=np.uint8)
        candidate = {
            "text": "123456",
            "box": [[10, 10], [120, 10], [120, 60], [10, 60]],
        }
        diagnostics = {}
        with patch.object(
            cropped_odometer, "detect_cropped_display", return_value=candidate
        ), patch.object(
            cropped_odometer, "classify_cropped_display", return_value="unknown"
        ), patch.object(cropped_odometer, "recognize_variants", return_value=[]):
            result = cropped_odometer.read_cropped_odometer(
                image, [], lambda _images: None, diagnostics=diagnostics
            )
        self.assertIsNone(result)
        self.assertEqual(diagnostics["transformation"]["type"], "perspective")
        self.assertEqual(diagnostics["image"].shape[0], 96)

    def test_horizontal_candidate_rectification_remains_supported(self):
        frame = np.zeros((100, 240, 3), dtype=np.uint8)
        candidate = {"box": [[20, 30], [180, 30], [180, 65], [20, 65]]}
        crop = rectify_candidate(frame, candidate)
        self.assertIsNotNone(crop)
        self.assertEqual(crop.shape[0], 96)


if __name__ == "__main__":
    unittest.main()
