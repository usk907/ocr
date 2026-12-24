"""Regression tests for Priority 1-4 improvements: numeric recognizer, incomplete guard, false acceptance."""
import csv
import json
import unittest
from pathlib import Path

import numpy as np

from analysis.acceptance import acceptance_fields, odometer_decision
from analysis.dashboard import distance_confidence, semantic_candidates
from analysis.detector import annotate
from analysis.numeric_recognizer import (
    clean_numeric_token,
    expand_display_box,
    recognize_display_crop,
)
from analysis.pipeline import DashboardAnalyzer
from analysis.validation import confirm, finalize, format_response, refine_candidates, validate


ROOT = Path(__file__).resolve().parents[1]


def _obs(text, name, orientation="original", score=0.99, x=10, y=10, w=120, h=24):
    box = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    return {
        "text": text,
        "confidence": score,
        "sourcePass": name,
        "orientation": orientation,
        "box": box,
        "originalBox": box,
        "level": "high",
    }


def _run_v2(rows, displays=()):
    analyzer = DashboardAnalyzer(None, None)
    groups = analyzer.consolidate_ocr(rows)
    meta = {o["sourcePass"]: {"orientation": o["orientation"]} for o in rows}
    candidates, kind = semantic_candidates(groups, rows, meta)
    annotate(candidates, rows, displays)
    validate(candidates, rows, groups, analyzer.spatial_overlap)
    for c in candidates:
        g = next(g for g in groups if g["groupId"] == c["groupId"])
        distance_confidence(c, rows, g, kind == "analog_dial_possible")
    refine_candidates(candidates, rows, groups, analyzer.spatial_overlap, kind)
    return finalize(
        {
            "rawOcr": rows,
            "consolidatedOcr": groups,
            "candidateParameters": candidates,
            "parameters": confirm(candidates),
            "dashboardType": kind,
        }
    )


class TestNumericRecognizer(unittest.TestCase):
    def test_preserves_leading_zeros_and_decimals(self):
        t1 = clean_numeric_token("05977.6")
        self.assertEqual(t1["digits"], "05977.6")
        self.assertTrue(t1["hasExplicitDecimal"])
        self.assertIsNone(t1["unit"])

        t2 = clean_numeric_token("035904")
        self.assertEqual(t2["digits"], "035904")
        self.assertEqual(t2["value"], 35904)

    def test_truncated_unit_suffix_handled_safely(self):
        t1 = clean_numeric_token("11773k")
        self.assertEqual(t1["digits"], "11773")
        self.assertIsNone(t1["unit"])
        self.assertTrue(t1["unitTruncated"])

        t2 = clean_numeric_token("77062m")
        self.assertEqual(t2["digits"], "77062")
        self.assertTrue(t2["unitTruncated"])

        # Short tokens with stray letters must be rejected.
        self.assertIsNone(clean_numeric_token("12k"))
        self.assertIsNone(clean_numeric_token("10:17"))
        self.assertIsNone(clean_numeric_token("9838792835"))
        self.assertIsNone(clean_numeric_token("100 km/h"))

    def test_expand_display_box_clamps_to_bounds(self):
        box = [[5, 5], [105, 5], [105, 35], [5, 35]]
        quad = expand_display_box(box, 120, 50, pad_left_h=1.0, pad_right_h=1.0, pad_y_h=0.5)
        self.assertEqual(quad.shape, (4, 2))
        self.assertTrue(np.all(quad[:, 0] >= 0.0))
        self.assertTrue(np.all(quad[:, 0] <= 119.0))
        self.assertTrue(np.all(quad[:, 1] >= 0.0))
        self.assertTrue(np.all(quad[:, 1] <= 49.0))

    def test_recognize_display_crop_flags_edge_clip_and_conflict(self):
        crop = np.full((60, 200, 3), 120, dtype=np.uint8)
        calls = {"n": 0}

        def fake_ocr(_frame):
            calls["n"] += 1
            if calls["n"] == 1:
                return [{"text": "77062", "confidence": 0.99, "box": [[1, 10], [170, 10], [170, 50], [1, 50]]}]
            return [{"text": "177062", "confidence": 0.96, "box": [[15, 10], [180, 10], [180, 50], [15, 50]]}]

        res = recognize_display_crop(crop, fake_ocr, num_variants=2, is_mechanical=False)
        self.assertIn("conflicting_candidate", res["reasons"])
        self.assertTrue(res["uncertain"])
        self.assertEqual({c["digits"] for c in res["candidates"]}, {"77062", "177062"})


class TestPriority3FalseAcceptance(unittest.TestCase):
    def test_odov14_39009_with_strong_390094_cannot_be_accepted(self):
        ticks = [_obs(str(v), "original", x=250, y=y, w=40) for v, y in ((50, 10), (60, 50), (120, 90))]
        rows = [
            _obs("39009", "enhanced", score=0.999),
            _obs("39009", "high_resolution", score=1.0),
            _obs("39009", "display_1_raw", score=0.999),
            _obs("390094", "cw", orientation="cw", score=0.980),
            _obs("390094", "180", orientation="180", score=0.920),
        ] + ticks
        r = _run_v2(rows)
        pub = format_response(r)
        self.assertEqual(r["status"], "REDO")
        self.assertTrue(r["redoRequired"])
        self.assertFalse(pub["odometerAccepted"])
        self.assertNotIn("odometer", r["extractedData"])
        # Stronger longer candidate 390094 must NOT be pruned as weak noise.
        cand_digits = [c["digits"] for c in r["candidateParameters"] if c["field"] == "odometer"]
        self.assertIn("390094", cand_digits)

    def test_odovik040_1773_with_11773k_blocked_and_ranks_11773_first(self):
        rows = [
            _obs("1773", "cw", orientation="cw", score=0.98),
            _obs("1773", "enhanced", orientation="cw", score=0.97),
            _obs("1773", "targeted_crop_1", score=0.95),
            _obs("1773", "center_recovery", orientation="cw", score=0.94),
            _obs("11773", "display_1_raw", orientation="cw", score=0.93),
            _obs("11773", "display_1_enhanced", orientation="cw", score=0.92),
            _obs("11773k", "original", score=0.926),
        ]
        r = _run_v2(rows)
        pub = format_response(r)
        self.assertEqual(r["status"], "REDO")
        self.assertFalse(pub["odometerAccepted"])
        self.assertEqual(r["candidateParameters"][0]["digits"], "11773")

    def test_odov1_14257_with_strong_142574_blocked(self):
        ticks = [_obs(str(v), "original", x=250, y=y, w=40) for v, y in ((100, 10), (120, 50), (140, 90))]
        rows = [
            _obs("14257", "cw", orientation="cw", score=0.992),
            _obs("14257", "enhanced", orientation="cw", score=0.990),
            _obs("14257", "high_resolution", orientation="cw", score=0.995),
            _obs("142574", "display_1_raw", orientation="cw", score=0.92),
        ] + ticks
        r = _run_v2(rows)
        self.assertEqual(r["status"], "REDO")
        self.assertFalse(format_response(r)["odometerAccepted"])

    def test_acceptance_rejects_suspected_incomplete(self):
        item = {"value": 39009, "confidence": 0.95, "level": "high", "requiresReview": False, "suspectedIncomplete": True}
        dec = odometer_decision(item, redo=False)
        self.assertEqual(dec["state"], "review")
        self.assertIn("incomplete_display", dec["reasons"])
        self.assertFalse(acceptance_fields(item)["odometerAccepted"])


class TestDatasetAndGroundTruthIntegrity(unittest.TestCase):
    def test_detector_dataset_v2_leak_free(self):
        manifest_p = ROOT / "training" / "detector_dataset_v2" / "export_manifest.csv"
        if not manifest_p.is_file():
            self.skipTest("detector_dataset_v2 not built")
        rows = list(csv.DictReader(manifest_p.open("r", encoding="utf-8")))
        seen = {}
        for r in rows:
            if r["source"] == "external_mit_odometer_detection":
                self.assertNotIn(r["split"], ("val", "test"))
            self.assertEqual(seen.get(r["sha256"], r["split"]), r["split"])
            seen[r["sha256"]] = r["split"]

    def test_ground_truth_expansion_splits_disjoint_and_unpredicted(self):
        master_p = ROOT / "training" / "ground_truth" / "v1_reconciled_master.json"
        if not master_p.is_file():
            self.skipTest("ground truth master not built")
        items = json.loads(master_p.read_text(encoding="utf-8"))
        seen = {}
        for it in items:
            self.assertEqual(seen.get(it["sha256"], it["split"]), it["split"])
            seen[it["sha256"]] = it["split"]
            if it["status"] == "unlabeled":
                self.assertFalse(it["verified"])
                self.assertEqual(it["reading"], "")


if __name__ == "__main__":
    unittest.main()
