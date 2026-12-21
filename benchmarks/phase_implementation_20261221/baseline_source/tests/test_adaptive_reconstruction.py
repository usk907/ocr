import contextlib
import io
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from analysis.adaptive_reconstruction import (
    MAX_ADAPTIVE_WINDOWS, SOURCE_HASH, _segment_geometry, _transition, adaptive_verification,
    compare_masks,
)
from analysis.digit_segmentation import extract_adaptive_glyph, normalize_adaptive_digit
from analysis.digit_templates import DIGITS, eligible_real_templates, load_real_templates
from analysis.display_reconstruction import bend_digit, reconstruct_segment_digit
from analysis.visual_pipeline import run_visual_shadow


GEOMETRY = {"aspect": .57, "thickness": .09, "gap": .03, "slant": .08,
            "horizontalLength": .56, "verticalLength": .25}


class TemplateCatalogTests(unittest.TestCase):
    def test_real_catalog_crops_masks_and_provenance(self):
        groups, rows = load_real_templates()
        self.assertGreater(len(rows), 10)
        self.assertIs(rows, load_real_templates()[1])
        for row in rows:
            self.assertRegex(row["source_sha256"], r"^[0-9a-f]{64}$")
            self.assertIn(row["source_sha256"], groups)
            self.assertIn(row["digit"], DIGITS)
            self.assertEqual(row["mask"].shape, (48, 32))
            self.assertFalse(row["original_crop"].flags.writeable)
            self.assertGreater(row["aspect"], 0)
            self.assertGreater(row["stroke"], 0)

    def test_same_source_related_and_unknown_are_excluded(self):
        groups = {"self": {"groupA"}, "related": {"groupA", "groupB"}, "other": {"groupC"}}
        samples = tuple({"source_sha256": source, "label_status": status, "family": "mechanical"}
                        for source, status in (("self", "verified"), ("related", "verified"),
                                               ("other", "unverified"), ("other", "verified"),
                                               ("unknown", "verified")))
        catalog = groups, samples
        self.assertEqual(eligible_real_templates("self", "mechanical", catalog), (samples[3],))
        self.assertEqual(eligible_real_templates("unknown", "mechanical", catalog), ())
        self.assertEqual(eligible_real_templates("self", "digital", catalog), ())

    def test_enrollment_excludes_same_cohort_in_shipped_catalog(self):
        groups, _ = load_real_templates()
        source = next(digest for digest in groups if eligible_real_templates(digest, "mechanical"))
        choices = eligible_real_templates(source, "mechanical")
        self.assertTrue(choices)
        for sample in choices:
            self.assertTrue(groups[source].isdisjoint(groups[sample["source_sha256"]]))


class AdaptiveShapeTests(unittest.TestCase):
    def test_normalization_preserves_aspect_holes_and_small_disjoint_components(self):
        glyph = np.zeros((108, 44), np.uint8)
        cv2.rectangle(glyph, (3, 3), (38, 88), 255, 4)
        glyph[105:108, 20:26] = 255
        normalized = normalize_adaptive_digit(glyph)
        n, _ = cv2.connectedComponents(normalized)
        _, _, w, h = cv2.boundingRect(normalized)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(w / h, 38 / 108, delta=.06)
        _, hierarchy = cv2.findContours(normalized, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        self.assertTrue(np.any(hierarchy[0, :, 3] >= 0))

    def test_inverted_cells_yield_same_mask(self):
        cell = np.zeros((50, 35), np.uint8)
        cv2.ellipse(cell, (17, 25), (9, 16), 0, 0, 360, 240, 3)
        light = extract_adaptive_glyph(cell)
        dark = extract_adaptive_glyph(255 - cell)
        self.assertEqual((light["polarity"], dark["polarity"]), ("light", "dark"))
        np.testing.assert_array_equal(light["mask"], dark["mask"])

    def test_curvature_is_bounded_and_keeps_input(self):
        digit = reconstruct_segment_digit("4", GEOMETRY)
        original = digit.copy()
        np.testing.assert_array_equal(digit, bend_digit(digit, 0))
        self.assertFalse(np.array_equal(digit, bend_digit(digit, .08)))
        np.testing.assert_array_equal(bend_digit(digit, 1), bend_digit(digit, .08))
        np.testing.assert_array_equal(digit, original)

    def test_transition_reports_competing_consecutive_hypotheses(self):
        shape = {"binary": np.zeros((48, 32), np.uint8)}
        shape["binary"][:19, 5:22] = 255
        shape["binary"][30:, 10:27] = 255
        templates = {digit: [(reconstruct_segment_digit(digit, GEOMETRY), "")] for digit in DIGITS}
        hypotheses = _transition(shape, templates)
        self.assertEqual(len(hypotheses), 3)
        for entry in hypotheses:
            a, b = map(int, entry["pair"].split("/"))
            self.assertIn((a - b) % 10, (1, 9))
        shape["binary"][-3:] = 0
        self.assertIsNone(_transition(shape, templates))

    def test_seven_segment_geometry_requires_component_evidence(self):
        slot = reconstruct_segment_digit("8", GEOMETRY)
        shape = extract_adaptive_glyph(slot)
        self.assertIsNotNone(_segment_geometry(shape))
        self.assertGreater(cv2.connectedComponents(slot)[0], 5)
        glyph = np.zeros((48, 32), np.uint8)
        cv2.ellipse(glyph, (15, 23), (8, 17), 0, 0, 360, 255, 3)
        self.assertIsNone(_segment_geometry(extract_adaptive_glyph(glyph)))

    def test_metrics_distinguish_correct_competing_digit(self):
        observed = reconstruct_segment_digit("8", GEOMETRY)
        exact = compare_masks(observed, observed, structural=1.)
        wrong = compare_masks(observed, reconstruct_segment_digit("7", GEOMETRY), structural=.5)
        self.assertAlmostEqual(exact["score"], 1.)
        for name in ("dice", "iou", "correlation", "topology", "segmentAgreement"):
            self.assertGreater(exact[name], wrong[name], name)
        self.assertLess(exact["chamferPx"], wrong["chamferPx"])


class AdaptivePipelineTests(unittest.TestCase):
    @staticmethod
    def strip():
        image = np.zeros((52, 126), np.uint8)
        for i, digit in enumerate("808"):
            image[2:50, 42*i+5:42*i+37] = reconstruct_segment_digit(digit, GEOMETRY)
        return image

    def test_visual_competition_is_independent_of_ocr_text_and_cached(self):
        image = self.strip()
        cache = {}
        result = adaptive_verification(image, "808", cache)
        competitor = adaptive_verification(image, "707", cache)
        self.assertFalse(result["cacheHit"])
        self.assertTrue(competitor["cacheHit"])
        self.assertEqual(result["visualDigits"], competitor["visualDigits"])
        self.assertNotEqual(result["cells"][0]["ocrDigit"], competitor["cells"][0]["ocrDigit"])
        self.assertEqual(result["cells"][0]["candidates"], competitor["cells"][0]["candidates"])
        self.assertGreater(result["ocrSequenceDice"], competitor["ocrSequenceDice"])
        best, second = sorted([r["score"] for r in result["cells"][0]["candidates"].values()], reverse=True)[:2]
        self.assertAlmostEqual(result["cells"][0]["margin"], best - second, places=4)

    def test_processing_budget_is_per_request_and_cache_only_hits_remain_available(self):
        cache = {}
        with patch("analysis.adaptive_reconstruction._evaluate_window", return_value=None) as evaluate:
            for i in range(MAX_ADAPTIVE_WINDOWS + 1):
                result = adaptive_verification(np.full((48, 150), i, np.uint8), "123", cache)
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertEqual(evaluate.call_count, MAX_ADAPTIVE_WINDOWS)
            self.assertTrue(adaptive_verification(np.zeros((48, 150), np.uint8), "123", cache)["cacheHit"])

    def test_provenance_identity_is_request_local_and_in_cache_key(self):
        cache, photo = {}, self.strip()
        with patch("analysis.adaptive_reconstruction._evaluate_window", return_value=None) as evaluate:
            a = SOURCE_HASH.set("first")
            try:
                adaptive_verification(photo, "808", cache)
            finally:
                SOURCE_HASH.reset(a)
            adaptive_verification(photo, "808", cache)
            self.assertEqual(evaluate.call_count, 2)
            self.assertIsNone(SOURCE_HASH.get())

    def test_adaptive_gate_does_not_change_legacy_diagnostic_fields(self):
        cases = [("0", "1"), ("1", "0"), ("1", "1")]
        responses = []
        for shadow, adaptive in cases:
            env = {"OCR_VISUAL_SHADOW": shadow, "OCR_VISUAL_ADAPTIVE": adaptive, "OCR_VISUAL_DEBUG_DIR": ""}
            with (patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()),
                  patch("analysis.visual_pipeline.verify_odometer_candidate", return_value={"status": "legacy"})):
                responses.append(run_visual_shadow(self.strip(), [True], "808", "mechanical",
                                                   direct_window=True))
        self.assertEqual(responses[0], [])
        self.assertNotIn("adaptive", responses[1][0])
        self.assertEqual(responses[2][0].pop("adaptive")["status"], "diagnostic")
        # Durations are observations of separate calls.
        for response in responses[1:]:
            response[0].pop("verificationSeconds")
            response[0].pop("localizationSeconds")
        self.assertEqual(responses[1], responses[2])

