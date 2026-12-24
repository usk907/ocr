"""Reversible experimental V3 variant with region and rotation arbitration.

All failure categories and completeness signals here are diagnostic hypotheses;
they are never represented as verified causes or ground-truth labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from analysis.v3_pipeline import (EXPECTED_DIGIT_NAMES, ROTATIONS, _iou,
                                  _name_map, normalize_mileage,
                                  resolve_display_class_ids,
                                  validate_digit_class_mapping)

FAILURE_CATEGORIES = ("WRONG_REGION", "CROP_TRUNCATED", "OCR_TRUNCATED",
                      "ROTATION_CONFLICT", "OCR_CHARACTER_ERROR", "SOURCE_UNREADABLE")


@dataclass(frozen=True)
class ExperimentalConfig:
    detector_path: Path
    digit_model_path: Path
    detector_confidence: float = 0.15
    digit_confidence: float = 0.25
    image_size: int = 640
    crop_padding: float = 0.08
    ocr_confidence: float = 0.70
    device: str = "auto"
    display_class_ids: Optional[tuple[int, ...]] = None
    max_regions: int = 5
    min_complete_digits: int = 3
    max_mileage_digits: int = 10
    edge_margin_fraction: float = 0.12
    minimum_text_coverage: float = 0.45
    tiny_crop_area_fraction: float = 0.002
    max_crop_area_fraction: float = 0.35
    unreadable_laplacian_variance: float = 12.0
    unreadable_contrast_std: float = 8.0
    region_confidence_weight: float = 0.05


class ExperimentalV3Pipeline:
    def __init__(self, detector: Any, digit_model: Any, recognizer: Callable,
                 config: ExperimentalConfig, device: Optional[str] = None):
        self.detector, self.digit_model, self.recognizer = detector, digit_model, recognizer
        self.config = config
        self.device = device or config.device
        self.display_names = _name_map(getattr(detector, "names", {}))
        self.display_class_ids = resolve_display_class_ids(self.display_names, config.display_class_ids)
        self.digit_names = validate_digit_class_mapping(getattr(digit_model, "names", {}))

    @classmethod
    def load(cls, config: ExperimentalConfig, recognizer=None):
        for path in (config.detector_path, config.digit_model_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Model file not found: {path}")
        import torch
        from ultralytics import YOLO
        device = config.device
        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"
        if recognizer is None:
            from rapidocr import RapidOCR
            engine = RapidOCR()
            recognizer = engine.recognize_txt
        return cls(YOLO(str(config.detector_path)), YOLO(str(config.digit_model_path)),
                   recognizer, config, device)

    def _predict(self, model, image, confidence):
        results = model.predict(source=image, conf=confidence, imgsz=self.config.image_size,
                                device=self.device, verbose=False, max_det=100)[0]
        boxes = getattr(results, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        names = _name_map(getattr(results, "names", getattr(model, "names", {})))
        return [{"bbox": [round(float(v), 2) for v in box],
                 "confidence": round(float(score), 5), "class_id": int(cid),
                 "class_name": names.get(int(cid), str(cid))}
                for box, score, cid in zip(xyxy, confs, classes)]

    def _recognize(self, view):
        try:
            out = self.recognizer([view])
            texts = getattr(out, "txts", None)
            scores = getattr(out, "scores", None)
            if texts is None and isinstance(out, dict):
                texts, scores = out.get("txts", out.get("texts")), out.get("scores")
            if not texts:
                return "", 0.0, None
            return str(texts[0] or ""), float(scores[0]) if scores is not None and len(scores) else 0.0, None
        except Exception as exc:
            return "", 0.0, f"{type(exc).__name__}: {exc}"

    def _digit_reading(self, crop):
        try:
            detections = self._predict(self.digit_model, crop, self.config.digit_confidence)
        except Exception as exc:
            return None, [], f"{type(exc).__name__}: {exc}", []
        numeric = [d for d in detections if 1 <= d["class_id"] <= 10]
        numeric.sort(key=lambda d: ((d["bbox"][0] + d["bbox"][2]) / 2, -d["confidence"]))
        kept, alternatives = [], []
        for d in numeric:
            dup = next((x for x in kept if _iou(x["bbox"], d["bbox"]) >= 0.35), None)
            if dup is None:
                kept.append(d)
            elif d["confidence"] > dup["confidence"]:
                kept.remove(dup); alternatives.append(dup); kept.append(d)
            else:
                alternatives.append(d)
        kept.sort(key=lambda d: (d["bbox"][0] + d["bbox"][2]) / 2)
        return "".join(self.digit_names[d["class_id"]] for d in kept) or None, detections, None, alternatives

    def _quality(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return {"laplacian_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3),
                "contrast_std": round(float(gray.std()), 3)}

    def _analyze_region(self, image, detection, quality):
        h, w = image.shape[:2]
        bx1, by1, bx2, by2 = detection["bbox"]
        raw_w, raw_h = max(0.0, bx2 - bx1), max(0.0, by2 - by1)
        px, py = raw_w * self.config.crop_padding, raw_h * self.config.crop_padding
        fx1, fy1, fx2, fy2 = bx1 - px, by1 - py, bx2 + px, by2 + py
        x1, y1 = max(0, int(np.floor(fx1))), max(0, int(np.floor(fy1)))
        x2, y2 = min(w, int(np.ceil(fx2))), min(h, int(np.ceil(fy2)))
        crop = image[y1:y2, x1:x2]
        cw, ch = (x2 - x1), (y2 - y1)
        area_fraction = (cw * ch) / max(1, w * h)
        touches_image_edge = fx1 < 0 or fy1 < 0 or fx2 > w or fy2 > h
        if crop.size == 0 or cw < 2 or ch < 2:
            return {"bbox": detection["bbox"], "detector_confidence": detection["confidence"],
                    "crop_bounds": [x1, y1, x2, y2], "status": "INVALID_CROP",
                    "selected_candidate": None, "rotation_candidates": [],
                    "crop_diagnostics": {"width_px": cw, "height_px": ch,
                        "aspect_ratio": None, "area_fraction": area_fraction,
                        "source_edge_clipped": touches_image_edge,
                        "text_coverage": None, "potential_missing_leading_digits": None,
                        "potential_missing_trailing_digits": None},
                    "diagnostic_failure_categories": ["CROP_TRUNCATED"],
                    "category_evidence": {"CROP_TRUNCATED": ["empty_or_too_small_crop"]},
                    "uncertainty_reasons": ["selected_region_produced_empty_crop"],
                    "review_required": True}

        rotation_candidates = []
        for angle, code in ROTATIONS:
            view = crop if code is None else cv2.rotate(crop, code)
            raw, confidence, error = self._recognize(view)
            parsed = normalize_mileage(raw)
            digits = parsed.get("digits")
            n_digits = sum(ch.isdigit() for ch in digits or "")
            expected_axis = (0, 180) if cw >= ch else (90, 270)
            rotation_candidates.append({"angle": angle, "raw_text": raw,
                "normalized_mileage": digits, "numeric_value": parsed.get("value"),
                "ocr_confidence": round(confidence, 5), "valid": parsed["valid"],
                "normalization_reason": parsed.get("reason"), "recognition_error": error,
                "numeric_groups": parsed.get("numeric_groups", []),
                "digit_count": n_digits, "complete_length": self.config.min_complete_digits <= n_digits <= self.config.max_mileage_digits,
                "orientation_plausibility": "preferred_axis" if angle in expected_axis else "alternate_axis",
                "orientation_score": 1.0 if angle in expected_axis else 0.65})

        digit_reading, digit_detections, digit_error, alternatives = self._digit_reading(crop)
        numeric_boxes = [d for d in digit_detections if 1 <= d["class_id"] <= 10]
        text_coverage = None
        left_margin = right_margin = None
        if numeric_boxes:
            min_x = min(d["bbox"][0] for d in numeric_boxes)
            max_x = max(d["bbox"][2] for d in numeric_boxes)
            text_coverage = max(0.0, min(1.0, (max_x - min_x) / max(1, cw)))
            left_margin = max(0.0, min(1.0, min_x / max(1, cw)))
            right_margin = max(0.0, min(1.0, (cw - max_x) / max(1, cw)))
        edge_margin = self.config.edge_margin_fraction
        crop_diag = {"width_px": cw, "height_px": ch,
            "aspect_ratio": round(cw / max(1, ch), 5),
            "area_fraction": round(area_fraction, 6),
            "source_edge_clipped": bool(touches_image_edge),
            "detector_box_crop_margins_px": [round(bx1 - x1, 2), round(by1 - y1, 2),
                                               round(x2 - bx2, 2), round(y2 - by2, 2)],
            "digit_detection_count": len(numeric_boxes),
            "digit_string_length": len(digit_reading or ""),
            "text_coverage": round(text_coverage, 5) if text_coverage is not None else None,
            "text_left_margin_fraction": round(left_margin, 5) if left_margin is not None else None,
            "text_right_margin_fraction": round(right_margin, 5) if right_margin is not None else None,
            "potential_missing_leading_digits": bool(left_margin is not None and left_margin > edge_margin),
            "potential_missing_trailing_digits": bool(right_margin is not None and right_margin > edge_margin),
            "text_coverage_source": "secondary_digit_detector_boxes; diagnostic proxy, not OCR text boxes"}

        valid = [c for c in rotation_candidates if c["valid"]]
        all_readings = {c["normalized_mileage"] for c in valid}
        substring = any(len(a) < len(b) and a in b for a in all_readings for b in all_readings if a != b)
        # A numerically long enough candidate is still not complete when it is
        # a strict substring of another supported rotation candidate.
        complete = [c for c in valid if c["complete_length"] and not any(
            len(c["normalized_mileage"]) < len(other["normalized_mileage"])
            and c["normalized_mileage"] in other["normalized_mileage"]
            for other in valid if other is not c)]
        complete_readings = {c["normalized_mileage"] for c in complete}
        conflict = len(complete_readings) > 1
        # Prefer physically plausible axis and full sequences. OCR score is only
        # a final tie-break and cannot override a shorter sequence or conflict.
        pool = complete or valid
        chosen = max(pool, key=lambda c: (c["orientation_score"], c["digit_count"],
                                          c["ocr_confidence"]), default=None)
        cats, evidence, reasons = [], {}, []
        def add(category, why):
            if category not in cats: cats.append(category)
            evidence.setdefault(category, []).append(why)
        if touches_image_edge:
            add("CROP_TRUNCATED", "padded detector crop crossed source image boundary")
        if (left_margin is not None and left_margin > edge_margin) or (right_margin is not None and right_margin > edge_margin):
            add("CROP_TRUNCATED", "digit-box span leaves an unusually large crop-edge margin")
        if text_coverage is not None and text_coverage < self.config.minimum_text_coverage:
            add("CROP_TRUNCATED", "digit-box span covers a small fraction of crop width")
        if substring:
            add("OCR_TRUNCATED", "a shorter valid reading is a substring of a longer rotation reading")
        if conflict:
            add("ROTATION_CONFLICT", "complete-length rotation candidates disagree")
        if digit_reading and chosen and digit_reading != chosen["normalized_mileage"]:
            add("OCR_CHARACTER_ERROR", "digit-model diagnostic string disagrees with chosen RapidOCR string")
        if quality["laplacian_variance"] < self.config.unreadable_laplacian_variance or quality["contrast_std"] < self.config.unreadable_contrast_std:
            add("SOURCE_UNREADABLE", "image sharpness or contrast is below configured diagnostic threshold")

        status = "CANDIDATE"
        if chosen is None:
            status = "NO_VALID_READING"
            reasons.append("no_supported_numeric_rotation")
        elif conflict:
            status = "REVIEW_REQUIRED"
            reasons.append("complete_length_rotations_disagree")
        elif substring:
            status = "POSSIBLE_TRUNCATION"
            reasons.append("shorter_rotation_reading_is_substring_of_longer_reading")
        elif chosen["ocr_confidence"] < self.config.ocr_confidence:
            status = "LOW_CONFIDENCE"
            reasons.append("selected_reading_below_configured_ocr_confidence")
        if len(valid) > 1 and len(all_readings) > 1 and not conflict and not substring:
            status = "REVIEW_REQUIRED"
            reasons.append("valid_rotations_disagree")
            add("ROTATION_CONFLICT", "valid rotation candidates disagree")
        if cats:
            reasons.extend(f"diagnostic_{c.lower()}" for c in cats)
        if digit_error:
            reasons.append("digit_model_error")
        if cats and status == "CANDIDATE":
            status = "REVIEW_REQUIRED"
            reasons.append("crop_or_model_disagreement_diagnostic_requires_review")
        plausible_area = self.config.tiny_crop_area_fraction <= area_fraction <= self.config.max_crop_area_fraction
        coverage_score = 0.25 if text_coverage is None else min(0.4, text_coverage * 0.4)
        region_score = (2.0 if chosen else 0.0) + (0.8 if chosen and chosen["complete_length"] else 0.0)
        region_score += (0.4 if chosen and chosen["orientation_plausibility"] == "preferred_axis" else 0.0)
        region_score += coverage_score + (0.2 if plausible_area else -0.4)
        region_score -= 0.9 if touches_image_edge else 0.0
        region_score -= 0.5 if conflict or substring else 0.0
        region_score += detection["confidence"] * self.config.region_confidence_weight
        return {"bbox": detection["bbox"], "detector_confidence": detection["confidence"],
            "crop_bounds": [x1, y1, x2, y2], "status": status,
            "selected_candidate": chosen["normalized_mileage"] if chosen else None,
            "selected_numeric_value": chosen["numeric_value"] if chosen else None,
            "selected_angle": chosen["angle"] if chosen else None,
            "ocr_confidence": chosen["ocr_confidence"] if chosen else None,
            "rotation_candidates": rotation_candidates, "digit_model_reading": digit_reading,
            "digit_detections": digit_detections, "digit_alternatives": alternatives,
            "digit_model_error": digit_error, "crop_diagnostics": crop_diag,
            "diagnostic_failure_categories": cats, "category_evidence": evidence,
            "region_score": round(region_score, 5), "uncertainty_reasons": list(dict.fromkeys(reasons)),
            "review_required": status != "CANDIDATE"}

    def analyze(self, image: np.ndarray) -> dict[str, Any]:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0 or image.ndim != 3:
            return {"status": "INVALID_CROP", "selected_candidate": None, "review_required": True,
                    "diagnostic_failure_categories": ["SOURCE_UNREADABLE"],
                    "category_evidence": {"SOURCE_UNREADABLE": ["empty_or_invalid_source_image"]},
                    "uncertainty_reasons": ["invalid_or_empty_image"], "regions": [], "detections": []}
        detections = self._predict(self.detector, image, self.config.detector_confidence)
        valid = [d for d in detections if d["class_id"] in self.display_class_ids]
        h, w = image.shape[:2]
        quality = self._quality(image)
        if not valid:
            categories = ["SOURCE_UNREADABLE"] if (quality["laplacian_variance"] < self.config.unreadable_laplacian_variance or quality["contrast_std"] < self.config.unreadable_contrast_std) else []
            evidence = {"SOURCE_UNREADABLE": ["image sharpness or contrast below configured threshold"]} if categories else {}
            return {"status": "NO_DETECTION", "selected_candidate": None, "detection_count": len(detections),
                    "detections": detections, "regions": [], "image_quality": quality,
                    "review_required": True, "diagnostic_failure_categories": categories,
                    "category_evidence": evidence, "uncertainty_reasons": ["display_detector_returned_no_valid_box"]}
        # Preserve all plausible boxes up to the explicit configuration cap.
        regions_to_eval = sorted(valid, key=lambda d: d["confidence"], reverse=True)[:max(1, self.config.max_regions)]
        regions = [self._analyze_region(image, d, quality) for d in regions_to_eval]
        chosen_region = max(regions, key=lambda r: r.get("region_score", -1))
        all_readings = {r.get("selected_candidate") for r in regions if r.get("selected_candidate")}
        region_conflict = len(all_readings) > 1
        categories = list(chosen_region.get("diagnostic_failure_categories", []))
        evidence = dict(chosen_region.get("category_evidence", {}))
        reasons = list(chosen_region.get("uncertainty_reasons", []))
        status = chosen_region["status"]
        if region_conflict:
            categories.append("WRONG_REGION")
            evidence.setdefault("WRONG_REGION", []).append("evaluated detector regions produced different mileage candidates")
            reasons.append("multiple_display_regions_produced_conflicting_candidates")
            status = "REVIEW_REQUIRED"
        area_fraction = chosen_region["crop_diagnostics"].get("area_fraction")
        if area_fraction is not None and (area_fraction < self.config.tiny_crop_area_fraction or area_fraction > self.config.max_crop_area_fraction):
            categories.append("WRONG_REGION")
            evidence.setdefault("WRONG_REGION", []).append("selected crop area is outside configured plausible range")
            reasons.append("crop_geometry_outside_configured_range")
            if status == "CANDIDATE": status = "REVIEW_REQUIRED"
        if len(valid) > 1:
            reasons.append("multiple_plausible_display_boxes_evaluated")
        return {"status": status, "selected_candidate": chosen_region.get("selected_candidate"),
            "selected_numeric_value": chosen_region.get("selected_numeric_value"),
            "selected_angle": chosen_region.get("selected_angle"),
            "ocr_confidence": chosen_region.get("ocr_confidence"),
            "selected_bbox": chosen_region["bbox"], "crop_bounds": chosen_region["crop_bounds"],
            "detector_confidence": chosen_region["detector_confidence"],
            "detection_count": len(detections), "detections": detections,
            "regions_evaluated": len(regions), "regions": regions,
            "rotation_candidates": chosen_region["rotation_candidates"],
            "digit_model_reading": chosen_region.get("digit_model_reading"),
            "digit_detections": chosen_region.get("digit_detections", []),
            "digit_alternatives": chosen_region.get("digit_alternatives", []),
            "digit_model_error": chosen_region.get("digit_model_error"),
            "crop_diagnostics": chosen_region["crop_diagnostics"],
            "image_quality": quality,
            "diagnostic_failure_categories": list(dict.fromkeys(categories)),
            "category_evidence": evidence, "uncertainty_reasons": list(dict.fromkeys(reasons)),
            "review_required": status != "CANDIDATE"}
