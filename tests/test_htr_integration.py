"""Tests for optional HTRNet secondary recognizer, shadow safety, and benchmark runner."""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bill_ocr
import htr_inference
import main
from benchmarks.compare_htr import compute_cer, compute_wer, run_benchmark
from bill_parser import extract_bill_data
from parsers.odometer import parse_odometer


def _make_classes_file(path: Path, count: int = 79) -> list[str]:
    alphabet = list("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,:/-+()&#'\"!?;=% ")
    chars = alphabet[:count]
    np.save(str(path), np.array(chars, dtype="<U1"))
    return chars


class TestHTRPreprocessingAndDecoding(unittest.TestCase):
    def test_preprocess_preserves_contrast_and_aspect_ratio(self) -> None:
        img = np.full((64, 256), 255, dtype=np.uint8)
        img[16:48, 40:200] = 20  # dark ink stroke
        out = htr_inference.preprocess_htr_image(img)
        self.assertEqual(out.shape, (1, 128, 1024))
        self.assertEqual(out.dtype, np.float32)
        # White padding border becomes 0.0; dark ink becomes high (~0.92)
        self.assertAlmostEqual(float(out[0, 0, 0]), 0.0, places=4)
        self.assertGreater(float(out.max()), 0.85)
        self.assertLessEqual(float(out.max()), 1.0)

    def test_preprocess_float_0_1_not_double_divided(self) -> None:
        img_u8 = np.full((32, 128), 255, dtype=np.uint8)
        img_u8[8:24, 16:96] = 0
        img_f01 = img_u8.astype(np.float32) / 255.0
        out_u8 = htr_inference.preprocess_htr_image(img_u8)
        out_f01 = htr_inference.preprocess_htr_image(img_f01)
        np.testing.assert_allclose(out_u8, out_f01, atol=1e-3)

    def test_preprocess_rejects_invalid_and_oversized_inputs(self) -> None:
        with self.assertRaises(ValueError):
            htr_inference.preprocess_htr_image(None)
        with self.assertRaises(ValueError):
            htr_inference.preprocess_htr_image(np.array([], dtype=np.uint8))
        nan_img = np.full((16, 16), np.nan, dtype=np.float32)
        with self.assertRaises(ValueError):
            htr_inference.preprocess_htr_image(nan_img)
        with patch.object(htr_inference, "MAX_RAW_PIXELS", 100):
            with self.assertRaises(ValueError):
                htr_inference.preprocess_htr_image(np.zeros((20, 20), dtype=np.uint8))

    def test_ctc_greedy_and_beam_handle_repeats_and_blanks(self) -> None:
        classes = ["a", "b", "c"]
        # Sequence: a, a, blank, a, b, blank, blank, c, c  -> "aabc"
        seq = [1, 1, 0, 1, 2, 0, 0, 3, 3]
        logits = np.full((len(seq), 4), -10.0, dtype=np.float32)
        for t, idx in enumerate(seq):
            logits[t, idx] = 10.0
        greedy = htr_inference.ctc_greedy_decode(logits, classes)
        beam = htr_inference.ctc_beam_search_decode(logits, classes, beam_width=5)
        self.assertEqual(greedy["text"], "aabc")
        self.assertEqual(beam["text"], "aabc")
        self.assertGreater(greedy["confidence"], 0.99)

        # All blanks -> empty string
        blanks = np.full((5, 4), -10.0, dtype=np.float32)
        blanks[:, 0] = 10.0
        self.assertEqual(htr_inference.ctc_greedy_decode(blanks, classes)["text"], "")


class TestHTRLoadingAndSafety(unittest.TestCase):
    def test_no_model_loaded_at_import_and_missing_files_fail_safely(self) -> None:
        self.assertIsNone(htr_inference._SINGLETON)
        rec = htr_inference.HTRRecognizer("missing.pt", "missing_classes.npy")
        self.assertFalse(rec.load())
        self.assertIsNotNone(rec.load_error)
        out = rec.recognize(np.full((32, 128), 255, dtype=np.uint8))
        self.assertEqual(out["text"], "")
        self.assertIsNotNone(out["error"])

    def test_vocab_validation_rejects_bad_length_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            short_cls = tmp / "short.npy"
            np.save(str(short_cls), np.array(["a", "b"], dtype="<U1"))
            with self.assertRaises(ValueError):
                htr_inference.load_classes(short_cls, expected_size=79)

            dup_cls = tmp / "dup.npy"
            np.save(str(dup_cls), np.array(["a"] * 79, dtype="<U1"))
            with self.assertRaises(ValueError):
                htr_inference.load_classes(dup_cls, expected_size=79)

            ok_cls = tmp / "ok.npy"
            expected = _make_classes_file(ok_cls, 79)
            self.assertEqual(htr_inference.load_classes(ok_cls, expected_size=79), expected)

    def test_invalid_checkpoint_and_ram_guard_fail_safely(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cls_path = tmp / "classes.npy"
            _make_classes_file(cls_path, 79)
            bad_ckpt = tmp / "bad.pt"
            bad_ckpt.write_bytes(b"corrupt checkpoint bytes")
            rec = htr_inference.HTRRecognizer(bad_ckpt, cls_path)
            self.assertFalse(rec.load())
            self.assertIsNotNone(rec.load_error)

            with patch.object(htr_inference, "_available_ram_mb", return_value=50.0):
                rec_ram = htr_inference.HTRRecognizer(bad_ckpt, cls_path, min_available_ram_mb=200)
                self.assertFalse(rec_ram.load())
                self.assertIn("MemoryError", rec_ram.load_error)

    def test_real_checkpoint_matching_if_accessible(self) -> None:
        ckpt = Path(r"C:\Users\kusha\Downloads\best_model.pt")
        try:
            exists = ckpt.is_file()
        except PermissionError:
            self.skipTest("Downloads checkpoint outside sandbox permission")
        if not exists:
            self.skipTest("best_model.pt not present in Downloads")
        info = htr_inference.validate_checkpoint_only(ckpt)
        self.assertTrue(info["valid"])
        self.assertEqual(info["num_tensors"], 132)
        self.assertEqual(info["total_params"], 7_368_177)
        self.assertEqual(info["rnn_output_shape"], [128, 1, 80])
        self.assertEqual(info["cnn_output_shape"], [128, 1, 80])

    def test_batch_cap_and_timeout(self) -> None:
        rec = htr_inference.HTRRecognizer("missing.pt", "missing.npy", max_batch_size=99)
        self.assertEqual(rec.max_batch_size, htr_inference.MAX_BATCH_SIZE_HARD)
        rec.loaded = True
        rec._model = MagicMock()
        rec._torch = MagicMock()
        rec.classes = [str(i) for i in range(79)]
        with patch("htr_inference.time.perf_counter", side_effect=[0.0, 20.0, 20.0]):
            preds = rec.recognize_batch([np.full((32, 128), 255, dtype=np.uint8)], timeout_seconds=1.0)
        self.assertEqual(preds[0]["error"], "timeout")

    def test_candidate_selector_and_unload(self) -> None:
        lines = [
            {"text": "CLEAR PRINT", "confidence": 0.98, "box": [[0, 0], [100, 0], [100, 30], [0, 30]]},
            {"text": "unclear note", "confidence": 0.62, "box": [[0, 40], [140, 40], [140, 75], [0, 75]]},
            {"text": "tiny", "confidence": 0.40, "box": [[0, 80], [30, 80], [30, 86], [0, 86]]},
        ]
        auto_cands = htr_inference.select_handwriting_candidates(lines, (500, 500, 3), bill_type="auto")
        self.assertEqual([c["text"] for c in auto_cands], ["unclear note"])
        written_cands = htr_inference.select_handwriting_candidates(lines, (500, 500, 3), bill_type="written")
        self.assertEqual([c["text"] for c in written_cands], ["unclear note", "CLEAR PRINT"])

        rec = htr_inference.HTRRecognizer("a.pt", "b.npy")
        rec.loaded = True
        rec._model = object()
        rec.unload()
        self.assertFalse(rec.loaded)
        self.assertIsNone(rec._model)


class TestPipelineShadowAndDisabledCompatibility(unittest.TestCase):
    def setUp(self) -> None:
        img = np.full((240, 400, 3), 255, dtype=np.uint8)
        cv2.putText(img, "Total 100", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        _, enc = cv2.imencode(".png", img)
        self.png_bytes = enc.tobytes()
        self.img = img
        self.client = TestClient(main.app)

    def test_bill_ocr_disabled_and_shadow_preserve_exact_response(self) -> None:
        fake_ocr = {
            "text": "Shop ABC\nInvoice No: 287\nTotal 7226",
            "lines": [
                {"text": "Shop ABC", "confidence": 0.95, "box": [[10, 10], [180, 10], [180, 40], [10, 40]]},
                {"text": "Invoice No: 287", "confidence": 0.72, "box": [[10, 50], [200, 50], [200, 80], [10, 80]]},
                {"text": "Total 7226", "confidence": 0.70, "box": [[10, 90], [200, 90], [200, 120], [10, 120]]},
            ],
            "confidence": 0.79,
        }
        with patch.object(bill_ocr, "run_ocr", return_value=fake_ocr):
            with patch.dict(os.environ, {"HTR_ENABLED": "false", "HTR_BILL_MODE": "off"}):
                base_res = bill_ocr.process_bill(self.png_bytes, "png", "auto")
            with patch.dict(os.environ, {"HTR_ENABLED": "true", "HTR_BILL_MODE": "shadow"}), \
                 patch("htr_inference.run_bill_htr_shadow") as mock_shadow:
                shadow_res = bill_ocr.process_bill(self.png_bytes, "png", "auto")
                mock_shadow.assert_called_once()
        self.assertEqual(base_res, shadow_res)
        for key in ("confidenceLevel", "satisfied", "data", "validation"):
            self.assertIn(key, shadow_res)
        for key in ("travelDate", "fromToLocation", "extractedFields"):
            self.assertIn(key, shadow_res["data"])

    def test_bill_shadow_failure_falls_back_cleanly(self) -> None:
        fake_ocr = {
            "text": "Invoice No: 12\nTotal 50",
            "lines": [{"text": "Invoice No: 12", "confidence": 0.60, "box": [[10, 10], [180, 10], [180, 40], [10, 40]]}],
            "confidence": 0.60,
        }
        with patch.object(bill_ocr, "run_ocr", return_value=fake_ocr), \
             patch.dict(os.environ, {"HTR_ENABLED": "true", "HTR_BILL_MODE": "shadow"}), \
             patch("htr_inference.run_bill_htr_shadow", side_effect=RuntimeError("boom")):
            res = bill_ocr.process_bill(self.png_bytes, "png", "written")
        self.assertTrue(res["success"])
        self.assertEqual(res["data"]["invoice_number"], "12")

    def test_odometer_disabled_and_shadow_preserve_exact_response(self) -> None:
        extracted = {
            "odometer": {"value": 12345, "confidence": 0.96, "level": "high"},
            "trip": None,
            "unit": {"value": "km"},
            "_clipped": False,
        }
        with patch.object(main, "run_best_pass", return_value=([], dict(extracted), "original")):
            with patch.dict(os.environ, {"HTR_ENABLED": "false", "HTR_ODOMETER_MODE": "off"}):
                base = self.client.post("/analyze", files={"file": ("o.png", self.png_bytes)}).json()
        with patch.object(main, "run_best_pass", return_value=([], dict(extracted), "original")):
            with patch.dict(os.environ, {"HTR_ENABLED": "true", "HTR_ODOMETER_MODE": "shadow"}), \
                 patch("htr_inference.run_odometer_htr_shadow") as mock_shadow:
                shadow = self.client.post("/analyze", files={"file": ("o.png", self.png_bytes)}).json()
                mock_shadow.assert_called_once()
        base.pop("processingTimeSec", None)
        shadow.pop("processingTimeSec", None)
        self.assertEqual(base, shadow)
        self.assertNotIn("htrShadow", shadow)

    def test_parsers_unchanged_compatibility(self) -> None:
        pages = [{"page_number": 1, "processing_method": "ocr", "raw_text": "Shop A\nInvoice No: 287\nTotal 7226", "ocr_lines": []}]
        data, val = extract_bill_data(pages)
        self.assertEqual(data["invoice_number"], "287")
        self.assertEqual(data["total_amount"], 7226.0)
        self.assertIn("extractedFields", data)
        self.assertIn("total_matches", val)

        odo = parse_odometer([{"text": "ODO 3126 km", "confidence": 0.97, "box": [[10, 10], [180, 10], [180, 45], [10, 45]]}])
        self.assertEqual(odo["odometer"]["value"], 3126)


class TestBenchmarkRunner(unittest.TestCase):
    def test_metrics_and_unavailable_htr_report(self) -> None:
        self.assertAlmostEqual(compute_cer("1234", "1244"), 0.25)
        self.assertAlmostEqual(compute_wer("one two three", "one two four"), 1.0 / 3.0)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img_p = tmp / "sample.png"
            cv2.imwrite(str(img_p), np.full((64, 240, 3), 255, dtype=np.uint8))
            manifest = tmp / "manifest.json"
            manifest.write_text(json.dumps({
                "samples": [
                    {"id": "b1", "type": "handwritten_bill", "image": "sample.png", "ground_truth": {"invoice_number": "287", "total_amount": "7226"}},
                    {"id": "o1", "type": "digital_odometer", "image": "sample.png", "ground_truth": {"odometer": "3126"}},
                ]
            }), encoding="utf-8")
            fake_rapid = MagicMock()
            fake_res = MagicMock()
            fake_res.txts = ["Invoice No: 287", "Total 7226"]
            fake_res.scores = [0.9, 0.9]
            fake_res.boxes = [
                np.array([[10, 10], [180, 10], [180, 30], [10, 30]]),
                np.array([[10, 35], [180, 35], [180, 55], [10, 55]]),
            ]
            fake_rapid.return_value = fake_res

            out_dir = tmp / "results"
            summary = run_benchmark(
                manifest,
                out_dir,
                model_path=str(tmp / "missing.pt"),
                classes_path=str(tmp / "missing.npy"),
                rapid_engine=fake_rapid,
            )
            self.assertTrue(summary["htr_status"].startswith("unavailable"))
            self.assertTrue((out_dir / "bill_comparison.csv").is_file())
            self.assertTrue((out_dir / "odometer_comparison.csv").is_file())
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "failed_cases.json").is_file())
            with (out_dir / "bill_comparison.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["rapid_exact_amount"], "True")
            self.assertEqual(rows[0]["htr_cer"], "")


if __name__ == "__main__":
    unittest.main()
