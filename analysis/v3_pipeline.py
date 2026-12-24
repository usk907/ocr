"""Isolated experimental V3 odometer OCR pipeline.

V3 uses a YOLO display detector to select a crop, RapidOCR recognition-only
over four rotations, and a secondary YOLO digit detector for diagnostics.
The digit detector never changes the selected OCR reading.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Optional

import cv2
import numpy as np


EXPECTED_DIGIT_NAMES = {
    0: "-", 1: "0", 2: "1", 3: "2", 4: "3", 5: "4", 6: "5",
    7: "6", 8: "7", 9: "8", 10: "9", 11: "X", 12: "odometer",
}
ROTATIONS = (
    (0, None),
    (90, cv2.ROTATE_90_CLOCKWISE),
    (180, cv2.ROTATE_180),
    (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
)


@dataclass(frozen=True)
class V3Config:
    detector_path: Path
    digit_model_path: Path
    detector_confidence: float = 0.15
    digit_confidence: float = 0.25
    image_size: int = 640
    crop_padding: float = 0.08
    ocr_confidence: float = 0.70
    device: str = "auto"
    display_class_ids: Optional[tuple[int, ...]] = None


def _name_map(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    return {}


def validate_digit_class_mapping(names: Any) -> dict[int, str]:
    actual = _name_map(names)
    if actual != EXPECTED_DIGIT_NAMES:
        raise ValueError(
            "Digit model class metadata mismatch; expected "
            f"{EXPECTED_DIGIT_NAMES}, got {actual}"
        )
    return actual


def resolve_display_class_ids(names: Any, configured: Optional[tuple[int, ...]] = None) -> tuple[int, ...]:
    actual = _name_map(names)
    if configured is not None:
        missing = sorted(set(configured) - set(actual))
        if missing:
            raise ValueError(f"Display class IDs absent from detector metadata: {missing}")
        return tuple(configured)
    matching = tuple(i for i, name in actual.items()
                     if any(token in name.lower() for token in ("odometer", "display")))
    if matching:
        return matching
    if len(actual) == 1:
        return (next(iter(actual)),)
    raise ValueError(f"Cannot infer display class from detector metadata: {actual}")


def normalize_mileage(raw_text: str) -> dict[str, Any]:
    """Normalize one numeric mileage token without discarding leading zeroes."""
    raw = str(raw_text or "")
    text = raw.strip()
    if not text:
        return {"value": None, "digits": None, "valid": False, "reason": "empty_text"}
    # Detect multiple independent numeric groups before any whitespace cleanup.
    unit_removed = re.sub(r"\s*(?:kilometers?|kms?|km|miles?|mi)\s*$", "", text, flags=re.I).strip()
    groups = re.findall(r"\d+(?:\.\d+)?", unit_removed)
    if len(groups) > 1:
        return {"value": None, "digits": None, "valid": False,
                "reason": "multiple_numeric_groups", "numeric_groups": groups}
    match = re.fullmatch(r"\s*(\d+(?:\.\d{1,2})?)\s*(?:kilometers?|kms?|km|miles?|mi)?\s*", text, re.I)
    if not match:
        return {"value": None, "digits": None, "valid": False, "reason": "non_numeric_or_unsupported_text"}
    digits = match.group(1)
    int_part, dot, frac = digits.partition(".")
    if len(int_part) > 10:
        return {"value": None, "digits": digits, "valid": False, "reason": "reading_too_long"}
    value: Any = int(digits.replace(".", "")) if not dot else float(digits)
    return {"value": value, "digits": digits, "valid": True, "reason": None}


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1, x2, y2 = a
    X1, Y1, X2, Y2 = b
    iw, ih = max(0.0, min(x2, X2) - max(x1, X1)), max(0.0, min(y2, Y2) - max(y1, Y1))
    inter = iw * ih
    aa, ab = max(0.0, x2 - x1) * max(0.0, y2 - y1), max(0.0, X2 - X1) * max(0.0, Y2 - Y1)
    return inter / max(1e-9, aa + ab - inter)


class V3Pipeline:
    def __init__(self, detector: Any, digit_model: Any, recognizer: Callable,
                 config: V3Config, device: Optional[str] = None):
        self.detector = detector
        self.digit_model = digit_model
        self.recognizer = recognizer
        self.config = config
        self.device = device or config.device
        self.display_names = _name_map(getattr(detector, "names", {}))
        self.display_class_ids = resolve_display_class_ids(self.display_names, config.display_class_ids)
        self.digit_names = validate_digit_class_mapping(getattr(digit_model, "names", {}))

    @classmethod
    def load(cls, config: V3Config, recognizer: Optional[Callable] = None) -> "V3Pipeline":
        for path in (config.detector_path, config.digit_model_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Model file not found: {path}")
        try:
            import torch
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError("V3 requires installed PyTorch and ultralytics") from exc
        device = config.device
        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"
        if recognizer is None:
            from rapidocr import RapidOCR
            engine = RapidOCR()
            recognizer = engine.recognize_txt
        detector, digit_model = YOLO(str(config.detector_path)), YOLO(str(config.digit_model_path))
        return cls(detector, digit_model, recognizer, config, device)

    def _predict(self, model: Any, image: np.ndarray, confidence: float) -> list[dict[str, Any]]:
        results = model.predict(source=image, conf=confidence, imgsz=self.config.image_size,
                                device=self.device, verbose=False, max_det=100)[0]
        rows = []
        boxes = getattr(results, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return rows
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        names = _name_map(getattr(results, "names", getattr(model, "names", {})))
        for box, score, class_id in zip(xyxy, confs, classes):
            rows.append({"bbox": [round(float(v), 2) for v in box],
                         "confidence": round(float(score), 5), "class_id": int(class_id),
                         "class_name": names.get(int(class_id), str(class_id))})
        return rows

    def _recognize(self, crop: np.ndarray) -> tuple[str, float, Optional[str]]:
        try:
            out = self.recognizer([crop])
        except Exception as exc:
            return "", 0.0, f"{type(exc).__name__}: {exc}"
        texts = getattr(out, "txts", None)
        scores = getattr(out, "scores", None)
        if texts is None and isinstance(out, dict):
            texts, scores = out.get("txts", out.get("texts")), out.get("scores")
        if not texts:
            return "", 0.0, None
        score = float(scores[0]) if scores is not None and len(scores) else 0.0
        return str(texts[0] or ""), score, None

    def analyze(self, image: np.ndarray) -> dict[str, Any]:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0 or image.ndim != 3:
            return {"status": "INVALID_CROP", "selected_candidate": None,
                    "uncertainty_reasons": ["invalid_or_empty_image"], "rotation_candidates": []}
        h, w = image.shape[:2]
        all_detections = self._predict(self.detector, image, self.config.detector_confidence)
        valid = [d for d in all_detections if d["class_id"] in self.display_class_ids]
        if not valid:
            return {"status": "NO_DETECTION", "selected_candidate": None,
                    "detection_count": len(all_detections), "detections": all_detections,
                    "uncertainty_reasons": ["display_detector_returned_no_valid_box"],
                    "rotation_candidates": []}
        selected = max(valid, key=lambda d: d["confidence"])
        bx1, by1, bx2, by2 = selected["bbox"]
        pad_x, pad_y = (bx2 - bx1) * self.config.crop_padding, (by2 - by1) * self.config.crop_padding
        x1, y1 = max(0, int(np.floor(bx1 - pad_x))), max(0, int(np.floor(by1 - pad_y)))
        x2, y2 = min(w, int(np.ceil(bx2 + pad_x))), min(h, int(np.ceil(by2 + pad_y)))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
            return {"status": "INVALID_CROP", "selected_candidate": None,
                    "detection_count": len(all_detections), "detections": all_detections,
                    "selected_bbox": selected["bbox"], "crop_bounds": [x1, y1, x2, y2],
                    "uncertainty_reasons": ["selected_box_produced_empty_crop"],
                    "rotation_candidates": []}

        rotation_candidates = []
        for angle, code in ROTATIONS:
            view = crop if code is None else cv2.rotate(crop, code)
            raw_text, score, recognition_error = self._recognize(view)
            normalized = normalize_mileage(raw_text)
            rotation_candidates.append({"angle": angle, "raw_text": raw_text,
                "normalized_mileage": normalized.get("digits"), "numeric_value": normalized.get("value"),
                "ocr_confidence": round(score, 5), "valid": normalized["valid"],
                "normalization_reason": normalized.get("reason"),
                "recognition_error": recognition_error,
                "numeric_groups": normalized.get("numeric_groups", [])})

        digit_error = None
        try:
            digit_detections = self._predict(self.digit_model, crop, self.config.digit_confidence)
        except Exception as exc:
            digit_detections = []
            digit_error = f"{type(exc).__name__}: {exc}"
        numeric = [d for d in digit_detections if 1 <= d["class_id"] <= 10]
        numeric.sort(key=lambda d: ((d["bbox"][0] + d["bbox"][2]) / 2.0, -d["confidence"]))
        kept: list[dict[str, Any]] = []
        alternatives: list[dict[str, Any]] = []
        for item in numeric:
            duplicate = next((d for d in kept if _iou(d["bbox"], item["bbox"]) >= 0.35), None)
            if duplicate is None:
                kept.append(item)
            elif item["confidence"] > duplicate["confidence"]:
                kept.remove(duplicate)
                alternatives.append(duplicate)
                kept.append(item)
            else:
                alternatives.append(item)
        kept.sort(key=lambda d: (d["bbox"][0] + d["bbox"][2]) / 2.0)
        digit_reading = "".join(self.digit_names[d["class_id"]] for d in kept)
        valid_candidates = [c for c in rotation_candidates if c["valid"]]
        distinct = sorted({c["normalized_mileage"] for c in valid_candidates if c["normalized_mileage"] is not None})
        reasons: list[str] = []
        chosen = max(valid_candidates, key=lambda c: c["ocr_confidence"], default=None)
        status = "CANDIDATE"
        if chosen is None:
            status = "NO_VALID_READING"
            reasons.append("no_rotation_produced_one_supported_numeric_reading")
            if any(c.get("normalization_reason") == "multiple_numeric_groups" for c in rotation_candidates):
                status = "REVIEW_REQUIRED"
                reasons.append("multiple_numeric_groups_in_ocr_output")
        else:
            related = [c for c in valid_candidates if c["normalized_mileage"] != chosen["normalized_mileage"]]
            readings = {c["normalized_mileage"] for c in valid_candidates if c["normalized_mileage"]}
            shorter = any(len(a) < len(b) and a in b for a in readings for b in readings if a != b)
            if shorter:
                status = "POSSIBLE_TRUNCATION"
                reasons.append("rotation_candidates_include_a_shorter_substring_reading")
            elif related:
                status = "REVIEW_REQUIRED"
                reasons.append("valid_rotations_disagree")
            if chosen["ocr_confidence"] < self.config.ocr_confidence and status == "CANDIDATE":
                status = "LOW_CONFIDENCE"
                reasons.append("selected_rapidocr_confidence_below_threshold")
            if digit_reading and digit_reading != chosen["normalized_mileage"]:
                reasons.append("diagnostic_digit_detector_disagrees_with_rapidocr")
                if status == "CANDIDATE":
                    status = "REVIEW_REQUIRED"
            if any(c.get("normalization_reason") == "multiple_numeric_groups" for c in rotation_candidates):
                reasons.append("one_or_more_rotations_contained_multiple_numeric_groups")
                if status in ("CANDIDATE", "LOW_CONFIDENCE"):
                    status = "REVIEW_REQUIRED"
        if digit_error:
            reasons.append("digit_detector_error: " + digit_error)

        return {"status": status,
            "selected_candidate": chosen["normalized_mileage"] if chosen else None,
            "selected_numeric_value": chosen["numeric_value"] if chosen else None,
            "selected_angle": chosen["angle"] if chosen else None,
            "ocr_confidence": chosen["ocr_confidence"] if chosen else None,
            "selected_bbox": selected["bbox"], "crop_bounds": [x1, y1, x2, y2],
            "detector_confidence": selected["confidence"], "detection_count": len(all_detections),
            "detections": all_detections, "rotation_candidates": rotation_candidates,
            "digit_model_reading": digit_reading or None, "digit_detections": digit_detections,
            "digit_model_error": digit_error,
            "digit_alternatives": alternatives, "digit_agreement": bool(digit_reading and chosen and digit_reading == chosen["normalized_mileage"]),
            "uncertainty_reasons": list(dict.fromkeys(reasons)),
            "review_required": status != "CANDIDATE"}
