"""Unit tests for offline AI-assisted odometer display box annotator and proposer."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import odometer_box_annotator as annotator_mod
from odometer_display_proposer import (
    _extract_numeric_clue,
    _merge_digit_clues,
    backup_annotation_file,
    forward_point,
    inverse_point,
    map_quad_to_original,
    pil_rotated_size,
    propose_display_box,
    run_batch_proposals,
    sha256_file,
)


def _rect_box(x1: float, y1: float, x2: float, y2: float):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class TestCoordinateMapping(unittest.TestCase):
    def test_round_trip_multiple_angles(self) -> None:
        w, h = 800, 600
        pts = [(0.0, 0.0), (123.5, 45.25), (400.0, 300.0), (799.0, 599.0)]
        for angle in (0, 15, 33, 90, 127, 180, 270, 303):
            pw, ph = pil_rotated_size(w, h, angle)
            for ox, oy in pts:
                px, py = forward_point(ox, oy, angle, w, h, pw, ph)
                rx, ry = inverse_point(px, py, angle, w, h, pw, ph)
                self.assertAlmostEqual(ox, rx, places=5, msg=f"angle={angle} x mismatch")
                self.assertAlmostEqual(oy, ry, places=5, msg=f"angle={angle} y mismatch")

    def test_map_quad_matches_pil_rotate(self) -> None:
        w, h = 640, 480
        orig_quad = [[200.0, 150.0], [420.0, 150.0], [420.0, 210.0], [200.0, 210.0]]
        for angle in (0, 15, 33, 90, 127, 180, 270, 303):
            pil_rot = Image.new("RGB", (w, h)).rotate(angle, expand=True)
            pw, ph = pil_rot.size
            self.assertEqual((pw, ph), pil_rotated_size(w, h, angle))
            prev_quad = [forward_point(x, y, angle, w, h, pw, ph) for x, y in orig_quad]
            mapped_quad, mapped_xyxy = map_quad_to_original(prev_quad, angle, w, h, pw, ph)
            for (ex, ey), (mx, my) in zip(orig_quad, mapped_quad):
                self.assertAlmostEqual(ex, mx, places=1)
                self.assertAlmostEqual(ey, my, places=1)
            self.assertEqual(mapped_xyxy, [200, 150, 420, 210])


class TestClueExtractionAndMerging(unittest.TestCase):
    def test_merges_nearby_digit_boxes(self) -> None:
        dets = [
            {"text": "65", "confidence": 0.96, "box": _rect_box(100, 200, 150, 240)},
            {"text": "165", "confidence": 0.98, "box": _rect_box(156, 200, 232, 240)},
        ]
        clues = [c for d in dets if (c := _extract_numeric_clue(d, dets, 640, 480)) is not None]
        self.assertEqual(len(clues), 2)
        merged = _merge_digit_clues(clues)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["raw"], "65165")

    def test_merges_split_six_digit_odometer(self) -> None:
        dets = [
            {"text": "172", "confidence": 0.95, "box": _rect_box(100, 200, 175, 240)},
            {"text": "159", "confidence": 0.97, "box": _rect_box(182, 200, 257, 240)},
        ]
        clues = [c for d in dets if (c := _extract_numeric_clue(d, dets, 640, 480)) is not None]
        merged = _merge_digit_clues(clues)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["raw"], "172159")

    def test_excludes_speedo_labels_clocks_trip_and_phone(self) -> None:
        dets = [
            {"text": "60 70 80", "confidence": 0.99, "box": _rect_box(200, 80, 380, 120)},
            {"text": "607080", "confidence": 0.99, "box": _rect_box(200, 120, 380, 160)},
            {"text": "100120", "confidence": 0.99, "box": _rect_box(200, 160, 380, 200)},
            {"text": "40", "confidence": 0.99, "box": _rect_box(60, 140, 100, 180)},
            {"text": "ODO", "confidence": 0.99, "box": _rect_box(100, 300, 150, 325)},
            {"text": "km/h", "confidence": 0.99, "box": _rect_box(260, 380, 340, 420)},
            {"text": "4:22", "confidence": 0.99, "box": _rect_box(380, 200, 460, 240)},
            {"text": "10:17 PM", "confidence": 0.99, "box": _rect_box(380, 120, 500, 160)},
            {"text": "TRIP 413.2", "confidence": 0.99, "box": _rect_box(100, 150, 260, 190)},
            {"text": "9838792835", "confidence": 0.99, "box": _rect_box(100, 420, 320, 450)},
            {"text": "\u2460", "confidence": 0.90, "box": _rect_box(200, 200, 230, 230)},
        ]
        clues = [c for d in dets if (c := _extract_numeric_clue(d, dets, 640, 480)) is not None]
        self.assertEqual(clues, [])

    def test_unicode_circled_digits_never_crash_proposal(self) -> None:
        img = Image.new("RGB", (400, 300), (100, 100, 100))
        dets = [
            {"text": "\u2460", "confidence": 0.95, "box": _rect_box(40, 40, 70, 70)},
            {"text": "\u2460 \u2461", "confidence": 0.95, "box": _rect_box(80, 40, 140, 70)},
        ]
        rec = propose_display_box(img, ocr_fn=lambda _arr: dets, model_info={"ocr_version": "PP-OCRv6"})
        self.assertEqual(rec["status"], "needs_manual_box")
        self.assertFalse(rec["approved"])


class TestProposeDisplayBox(unittest.TestCase):
    def test_cross_orientation_rejects_upside_down_speedo_ticks(self) -> None:
        img = Image.new("RGB", (600, 600), (40, 40, 40))

        # First try 180° (preferred) where upside-down ticks look like '788009'.
        # At 0° upright landmarks show '60', '70 80', 'km/h' at the same original pixels.
        call_idx = {"n": 0}

        def fake_ocr(_frame_bgr: np.ndarray):
            i = call_idx["n"]
            call_idx["n"] += 1
            if i == 0:
                # angle = 180: '788009' sits where '60','70 80' sit after 180° rotation
                return [
                    {"text": "788009", "confidence": 0.92, "box": _rect_box(180, 420, 420, 480)},
                ]
            if i == 1:
                # angle = 0: upright dial landmarks overlapping same original region [180..420, 120..180]
                return [
                    {"text": "60", "confidence": 0.99, "box": _rect_box(180, 120, 250, 180)},
                    {"text": "70 80", "confidence": 0.95, "box": _rect_box(260, 120, 420, 180)},
                    {"text": "km/h", "confidence": 0.99, "box": _rect_box(230, 460, 360, 510)},
                ]
            return []

        rec = propose_display_box(img, preferred_angle=180, ocr_fn=fake_ocr, model_info={"ocr_version": "PP-OCRv6"})
        self.assertEqual(rec["status"], "needs_manual_box")
        self.assertIsNone(rec["bbox_xyxy"])
        self.assertFalse(rec["approved"])

    def test_needs_manual_box_when_empty_or_clock_only(self) -> None:
        img = Image.new("RGB", (400, 300), (120, 120, 120))
        rec_empty = propose_display_box(img, ocr_fn=lambda _arr: [], model_info={"ocr_version": "PP-OCRv6"})
        self.assertEqual(rec_empty["status"], "needs_manual_box")
        self.assertIsNone(rec_empty["bbox_xyxy"])
        self.assertFalse(rec_empty["approved"])
        self.assertEqual(rec_empty["failure_reason"], "no_text_detected")

        rec_clock = propose_display_box(
            img,
            ocr_fn=lambda _arr: [{"text": "4:22", "confidence": 0.99, "box": _rect_box(150, 120, 250, 170)}],
            model_info={"ocr_version": "PP-OCRv6"},
        )
        self.assertEqual(rec_clock["status"], "needs_manual_box")
        self.assertIsNone(rec_clock["bbox_xyxy"])
        self.assertFalse(rec_clock["approved"])
        self.assertEqual(rec_clock["failure_reason"], "possible_clock_only")

    def test_pending_proposal_never_auto_approved(self) -> None:
        img = Image.new("RGB", (640, 480), (140, 140, 140))

        def fake_ocr(_arr):
            return [
                {"text": "ODO", "confidence": 0.99, "box": _rect_box(190, 195, 250, 225)},
                {"text": "123456", "confidence": 0.99, "box": _rect_box(190, 230, 430, 290)},
                {"text": "km", "confidence": 0.99, "box": _rect_box(438, 255, 480, 285)},
            ]

        rec = propose_display_box(img, ocr_fn=fake_ocr, model_info={"ocr_version": "PP-OCRv6"})
        self.assertEqual(rec["status"], "pending")
        self.assertFalse(rec["approved"])
        self.assertIsInstance(rec["bbox_xyxy"], list)
        self.assertEqual(len(rec["bbox_xyxy"]), 4)
        self.assertEqual(len(rec["quad_xy"]), 4)
        self.assertGreater(rec["confidence"], 0.7)


class TestBatchBackupAndResume(unittest.TestCase):
    def test_backup_preserves_approved_resumes_and_reuses_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img1 = tmp / "a_approved.png"
            img2 = tmp / "b_new.png"
            img3 = tmp / "c_dup_of_b.png"
            Image.new("RGB", (320, 240), (10, 20, 30)).save(img1)
            Image.new("RGB", (320, 240), (120, 130, 140)).save(img2)
            img3.write_bytes(img2.read_bytes())  # exact duplicate SHA-256

            sha1 = sha256_file(img1)
            approved_rec = {
                "image": str(img1.resolve()),
                "sha256": sha1,
                "width": 320,
                "height": 240,
                "bbox_xyxy": [10, 20, 120, 80],
                "rotation_degrees": 90,
                "meter_type": "digital",
                "lighting": "day",
                "approved": True,
                "status": "approved",
            }
            out_json = tmp / "annotations.json"
            out_json.write_text(json.dumps({"version": 1, "annotations": {sha1: approved_rec}}, indent=2), encoding="utf-8")

            ocr_calls = {"n": 0}

            def fake_ocr(_arr):
                ocr_calls["n"] += 1
                return [
                    {"text": "ODO", "confidence": 0.99, "box": _rect_box(80, 90, 130, 115)},
                    {"text": "54321", "confidence": 0.97, "box": _rect_box(80, 120, 230, 165)},
                ]

            summary = run_batch_proposals(
                [img1, img2, img3],
                out_json,
                report_dir=tmp,
                reprocess_pending=True,
                ocr_fn=fake_ocr,
                model_info={"ocr_version": "PP-OCRv6"},
            )
            self.assertTrue(summary["backup_file"])
            self.assertTrue(Path(summary["backup_file"]).exists())
            self.assertEqual(summary["skipped_existing"], 1)
            self.assertEqual(summary["duplicate_reused"], 1)
            self.assertEqual(summary["newly_processed"], 2)
            # Duplicate reused without calling OCR again (1 call only for img2 fast-exit)
            self.assertEqual(ocr_calls["n"], 1)

            saved = json.loads(out_json.read_text(encoding="utf-8"))["annotations"]
            self.assertEqual(saved[sha1], approved_rec)
            sha2 = sha256_file(img2)
            self.assertEqual(saved[sha2]["status"], "pending")
            self.assertFalse(saved[sha2]["approved"])

            # Verify CSV report columns and contents
            csv_path = Path(summary["csv_report"])
            self.assertTrue(csv_path.exists())
            with csv_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            for col in ("image", "proposed_bbox_xyxy", "confidence", "status", "failure_reason"):
                self.assertIn(col, rows[0])

            # Second run without --reprocess-pending skips all 3 existing hashes
            calls_before = ocr_calls["n"]
            summary2 = run_batch_proposals(
                [img1, img2, img3],
                out_json,
                report_dir=tmp,
                reprocess_pending=False,
                ocr_fn=fake_ocr,
                model_info={"ocr_version": "PP-OCRv6"},
            )
            self.assertEqual(summary2["skipped_existing"], 3)
            self.assertEqual(summary2["newly_processed"], 0)
            self.assertEqual(ocr_calls["n"], calls_before)

    def test_backup_helper_returns_none_if_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(backup_annotation_file(Path(td) / "missing.json"))


class TestAnnotatorModuleSanity(unittest.TestCase):
    def test_show_model_cli_flag_exits_cleanly(self) -> None:
        with mock.patch.object(sys, "argv", ["odometer_box_annotator.py", "--show-model"]):
            with mock.patch("builtins.print") as mp:
                annotator_mod.main()
                payload = json.loads(mp.call_args[0][0])
                self.assertIn("ocr_version", payload)
                self.assertIn("ppocr_v5_available", payload)


class TestAnnotatorUIWorkflow(unittest.TestCase):
    def _make_root(self):
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        root.withdraw()
        return root

    def _canvas_pt(self, app, px: float, py: float):
        return app.offset_x + px * app.scale, app.offset_y + py * app.scale

    def test_slider_presets_fine_adjust_and_zero_drift_box(self) -> None:
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img1 = tmp / "a.png"
            img2 = tmp / "b.png"
            Image.new("RGB", (640, 480), (60, 80, 100)).save(img1)
            Image.new("RGB", (640, 480), (90, 90, 90)).save(img2)
            out_json = tmp / "labels.json"
            existing_sha = sha256_file(img2)
            existing_rec = {
                "image": str(img2.resolve()),
                "sha256": existing_sha,
                "width": 640,
                "height": 480,
                "bbox_xyxy": [100, 120, 300, 180],
                "quad_xy": [[100.0, 120.0], [300.0, 120.0], [300.0, 180.0], [100.0, 180.0]],
                "rotation_degrees": 0,
                "meter_type": "digital",
                "lighting": "day",
                "approved": True,
                "status": "approved",
            }
            out_json.write_text(json.dumps({"version": 1, "annotations": {existing_sha: existing_rec}}), encoding="utf-8")

            root = self._make_root()
            try:
                app = annotator_mod.Annotator(root, tmp, out_json)
                app.canvas.config(width=900, height=700)
                root.update_idletasks()
                app.render(fast=False)

                # Slider bounds & readout sync
                self.assertEqual(int(float(app.angle_slider.cget("from"))), 0)
                self.assertEqual(int(float(app.angle_slider.cget("to"))), 359)
                for ang in (90, 180, 270, 0):
                    app.set_angle(ang)
                    self.assertEqual(app.angle, ang)
                    self.assertEqual(app.angle_readout.cget("text"), f"{ang}°")

                # Fine adjust controls (-5, -1, +1, +5) wrapping mod 360
                app.adjust_angle(-1)
                self.assertEqual(app.angle, 359)
                app.adjust_angle(5)
                self.assertEqual(app.angle, 4)
                app.adjust_angle(-5)
                self.assertEqual(app.angle, 359)
                app.adjust_angle(1)
                self.assertEqual(app.angle, 0)

                # Draw box at 33° and verify ZERO drift when sweeping slider through arbitrary & cardinal angles
                app.set_angle(33)
                cx1, cy1 = self._canvas_pt(app, 260, 280)
                cx2, cy2 = self._canvas_pt(app, 520, 350)
                app.begin_interact(SimpleNamespace(x=cx1, y=cy1))
                app.end_interact(SimpleNamespace(x=cx2, y=cy2))
                self.assertTrue(app.box_dirty)
                quad_initial = [list(p) for p in app.draft_quad_orig]
                box_initial = list(app.draft_bbox_orig)

                app._on_slider_press()
                for ang in (34, 45, 90, 127, 180, 270, 303, 15, 0, 33):
                    app._on_slider_move(str(ang))
                app._on_slider_release()
                self.assertEqual(app.draft_quad_orig, quad_initial)
                self.assertEqual(app.draft_bbox_orig, box_initial)

                # Undo reverts slider sweep back to 33°? Already at 33°; do one more angle step & undo.
                app.set_angle(303)
                self.assertEqual(app.angle, 303)
                app.undo()
                self.assertEqual(app.angle, 33)
                self.assertEqual(app.draft_quad_orig, quad_initial)

                # Verify move preserves tilt and corner resize updates box cleanly
                pb = app._active_preview_box()
                mx, my = self._canvas_pt(app, (pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0)
                app.begin_interact(SimpleNamespace(x=mx, y=my))
                app.end_interact(SimpleNamespace(x=mx + 20 * app.scale, y=my + 10 * app.scale))
                self.assertNotEqual(app.draft_quad_orig, quad_initial)
                app.undo()
                self.assertEqual(app.draft_quad_orig, quad_initial)

                # Approve saves full schema + creates backup + advances + preserves img2 approved
                app.meter.set("mechanical")
                app.lighting.set("night")
                app.approve()
                backups = list(tmp.glob("labels_backup_*.json"))
                self.assertEqual(len(backups), 1)
                saved = json.loads(out_json.read_text(encoding="utf-8"))["annotations"]
                sha1 = sha256_file(img1)
                self.assertTrue(saved[sha1]["approved"])
                self.assertEqual(saved[sha1]["status"], "approved")
                self.assertEqual(saved[sha1]["rotation_degrees"], 33)
                self.assertEqual(saved[sha1]["meter_type"], "mechanical")
                self.assertEqual(saved[sha1]["lighting"], "night")
                self.assertEqual(saved[sha1]["width"], 640)
                self.assertEqual(saved[sha1]["height"], 480)
                self.assertEqual(saved[sha1]["sha256"], sha1)
                self.assertEqual(saved[sha1]["quad_xy"], quad_initial)
                self.assertEqual(saved[existing_sha], existing_rec)
                # Advanced to img2; Skip preserves img2 approved
                self.assertEqual(app.index, 1)
                app.skip()
                saved2 = json.loads(out_json.read_text(encoding="utf-8"))["annotations"]
                self.assertEqual(saved2[existing_sha], existing_rec)

                # Manual review flags unclear image without guessing a box (on a new 3rd image)
                img3 = tmp / "c.png"
                Image.new("RGB", (640, 480), (20, 20, 20)).save(img3)
                app.paths.append(img3)
                app.index = 2
                app.show_image()
                app.set_angle(15)
                app.mark_manual_review("display_partly_cut_off")
                sha3 = sha256_file(img3)
                saved3 = json.loads(out_json.read_text(encoding="utf-8"))["annotations"]
                self.assertEqual(saved3[sha3]["status"], "needs_manual_box")
                self.assertFalse(saved3[sha3]["approved"])
                self.assertIsNone(saved3[sha3]["bbox_xyxy"])
                self.assertIsNone(saved3[sha3]["quad_xy"])
                self.assertEqual(saved3[sha3]["failure_reason"], "display_partly_cut_off")
                self.assertEqual(saved3[sha3]["rotation_degrees"], 15)

                # Reset reverts unsaved angle/box edits back to saved record
                app.set_angle(200)
                app.reset_edit()
                self.assertEqual(app.angle, 15)
                self.assertFalse(app.box_dirty)
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
