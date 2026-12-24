"""Offline V2/V3 odometer evidence ensemble; no production route integration."""
from __future__ import annotations

import re
import time
from typing import Any, Callable, Optional

from analysis.v3_pipeline import normalize_mileage


DECISION_CATEGORIES = (
    "AGREEMENT_CANDIDATE", "V2_ONLY_CANDIDATE", "V3_ONLY_CANDIDATE",
    "CONFLICT_REVIEW", "IDENTITY_CONFLICT", "NO_READING",
)
_FIELD_ALIASES = {"trip_a": "tripA", "trip_b": "tripB"}
_OTHER_VALUE_RE = re.compile(r"\b(?:TRIP\s*[AB]?|SPEED|KM\s*/\s*H|MPH|RPM|GEAR)\b|\b\d{1,2}:\d{2}\b", re.I)
_ODO_LABEL_RE = re.compile(r"\b(?:ODO(?:METER)?|TOTAL)\b", re.I)
_TRIP_LABEL_RE = re.compile(r"\bTR[I1L]?P(?:\s*[AB])?\b", re.I)
_DECIMAL_NUMBER_RE = re.compile(r"(?<!\d)\d+\.\d{1,2}(?!\d)")


def textual_mileage(value: Any) -> Optional[str]:
    """Validate a literal mileage string without float conversion or zero loss."""
    if value is None:
        return None
    text = str(value).strip()
    parsed = normalize_mileage(text)
    return parsed.get("digits") if parsed.get("valid") else None


def _field_name(value: Any) -> str:
    field = str(value or "").strip()
    return _FIELD_ALIASES.get(field.lower(), field)


def _item_digits(item: Any) -> Optional[str]:
    if not isinstance(item, dict):
        return None
    # `digits` is the literal source. Never derive a comparison string from a
    # numeric `value` when the literal representation is available.
    return textual_mileage(item.get("digits", item.get("value")))


def v2_evidence(response: Any, raw_ocr: Optional[list[dict]] = None,
                internal: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    response = response if isinstance(response, dict) else {}
    internal = internal if isinstance(internal, dict) else {}
    raw = raw_ocr if isinstance(raw_ocr, list) else []
    all_items = []
    for field, item in (internal.get("parameters") or {}).items():
        if isinstance(item, dict):
            all_items.append({**item, "field": item.get("field", field), "confirmed": True,
                              "evidence_source": "v2_internal_confirmed"})
    for item in internal.get("candidateParameters", []) or []:
        if isinstance(item, dict):
            all_items.append({**item, "evidence_source": "v2_internal_candidate"})
    items = response.get("candidateParameters")
    if isinstance(items, list):
        all_items.extend({**i, "evidence_source": "v2_public_candidate"}
                         for i in items if isinstance(i, dict))
    for field, item in (response.get("extractedData") or {}).items():
        if isinstance(item, dict):
            all_items.append({**item, "field": item.get("field", field), "confirmed": True,
                              "evidence_source": "v2_public_extracted"})

    candidates = []
    for item in all_items:
        field = _field_name(item.get("field"))
        literal = _item_digits(item)
        if not literal:
            continue
        candidates.append({
            "field": field, "mileage_text": literal,
            "source": item.get("evidence_source") or
                      ("extractedData" if item.get("confirmed") else "candidateParameters"),
            "confidence": item.get("confidence", item.get("recognitionScore")),
            "recognition_score": item.get("recognitionScore", item.get("ocrConfidence")),
            "requires_review": item.get("requiresReview"),
            "unit": item.get("unit"),
            "decimal_status": item.get("decimalStatus"),
            "decimal_placement_confidence": item.get("decimalPlacementConfidence"),
            "explicit_decimal_marker_supported": item.get("explicitDecimalMarkerSupported"),
            "identity": item.get("identity"),
            "identity_supported": item.get("identitySupported"),
            "mechanical_precision_unverified": bool(item.get("mechanicalPrecisionUnverified")
                or (item.get("confidenceEvidence") or {}).get("mechanicalPrecisionUnverified")),
            "evidence_source": item.get("evidence_source", "v2_public_response"),
            "raw_item": item,
        })

    odo = next((c for c in candidates if c["field"] == "odometer"
                and c["source"] in ("v2_public_extracted", "extractedData")), None)
    if odo is None:
        odo = next((c for c in candidates if c["field"] == "odometer"
                    and c["source"] == "v2_public_candidate"), None)
    if odo is None:
        odo = next((c for c in candidates if c["field"] == "odometer"), None)
    trips = [c for c in candidates if c["field"].lower().startswith("trip")]
    semantic_labels = []
    raw_decimal_evidence = []
    for det in raw:
        text = str(det.get("text", ""))
        for literal in _DECIMAL_NUMBER_RE.findall(text):
            raw_decimal_evidence.append({"literal": literal, "text": text,
                                         "confidence": det.get("confidence"),
                                         "source_pass": det.get("sourcePass"),
                                         "orientation": det.get("orientation"),
                                         "bbox_original": det.get("originalBox")})
        labels = []
        if _ODO_LABEL_RE.search(text): labels.append("ODO_OR_TOTAL")
        if _TRIP_LABEL_RE.search(text): labels.append("TRIP")
        if labels:
            semantic_labels.append({"text": text, "labels": labels,
                                    "confidence": det.get("confidence"),
                                    "source_pass": det.get("sourcePass"),
                                    "orientation": det.get("orientation"),
                                    "bbox_original": det.get("originalBox")})
    trip_values = sorted({c["mileage_text"] for c in trips})
    status = response.get("status")
    redo = response.get("redoRequired")
    satisfied = response.get("satisfied")
    if satisfied is None:
        satisfied = str(status or "").upper() == "SUCCESS" and redo is False
    return {
        "odometer_candidate": odo,
        "trip_candidates": trips,
        "trip_values": trip_values,
        "all_candidates": candidates,
        "raw_ocr": raw,
        "semantic_label_evidence": semantic_labels,
        "raw_decimal_evidence": raw_decimal_evidence,
        "status": status,
        "satisfied": satisfied,
        "redo_required": redo,
        "confidence_level": response.get("confidenceLevel"),
        "decision_reasons": response.get("decisionReasons", response.get("reasons")),
        "dashboard_type": response.get("dashboardType"),
        "internal_dashboard_type": internal.get("dashboardType"),
        "internal_trip_presence": internal.get("tripPresence"),
        "internal_trip_reasons": internal.get("tripReasons", []),
        "internal_semantic_candidates": internal.get("candidateParameters", []),
        "internal_confirmed_parameters": internal.get("parameters", {}),
        "raw_response": response,
    }


def v3_completeness(primary: dict[str, Any], image_shape: tuple[int, ...]) -> dict[str, Any]:
    height, width = image_shape[:2]
    box = primary.get("selected_bbox")
    crop = primary.get("crop_bounds")
    clipped = False
    area_fraction = None
    if box and len(box) == 4:
        x1, y1, x2, y2 = map(float, box)
        area_fraction = max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(1, width * height)
        clipped = x1 <= 0 or y1 <= 0 or x2 >= width or y2 >= height
    digit_boxes = [d.get("bbox") for d in primary.get("digit_detections", [])
                   if isinstance(d, dict) and d.get("class_id") in range(1, 11) and d.get("bbox")]
    coverage = None
    if digit_boxes and crop and len(crop) == 4:
        crop_w = max(1.0, float(crop[2]) - float(crop[0]))
        coverage = max(0.0, min(1.0, (max(b[2] for b in digit_boxes) - min(b[0] for b in digit_boxes)) / crop_w))
    valid_rotations = [c for c in primary.get("rotation_candidates", []) if c.get("valid")]
    readings = sorted({str(c.get("normalized_mileage")) for c in valid_rotations if c.get("normalized_mileage")})
    conflict = len(readings) > 1
    selected = primary.get("selected_candidate")
    digit_reading = primary.get("digit_model_reading")
    likely_incomplete = bool(clipped or (digit_reading is not None and len(digit_reading) < 3)
                             or (coverage is not None and coverage < 0.35)
                             or primary.get("status") in ("POSSIBLE_TRUNCATION", "INVALID_CROP"))
    return {"selected_bbox": box, "crop_bounds": crop, "source_edge_clipped": clipped,
            "crop_area_fraction": area_fraction, "digit_box_count": len(digit_boxes),
            "digit_row_coverage_fraction": coverage, "valid_rotation_texts": readings,
            "rotation_conflict": conflict, "likely_incomplete": likely_incomplete,
            "odo_identity_supported_by_v3": False if selected is not None else None,
            "limitations": "V3 detector class denotes display region, not ODO versus TRIP identity; digit boxes are diagnostic only."}


def should_invoke_v2(primary: dict[str, Any], completeness: dict[str, Any],
                     detector_weak_threshold: float = 0.35) -> list[str]:
    reasons = []
    status = primary.get("status")
    if status == "NO_DETECTION": reasons.append("no_display_detection")
    confidence = primary.get("detector_confidence")
    if confidence is not None and float(confidence) < detector_weak_threshold:
        reasons.append("weak_display_detection")
    if status in ("NO_VALID_READING", "INVALID_CROP") or primary.get("selected_candidate") is None:
        reasons.append("no_valid_v3_reading")
    if completeness.get("rotation_conflict"): reasons.append("conflicting_rotation_readings")
    if completeness.get("likely_incomplete"): reasons.append("incomplete_digit_row_or_crop_evidence")
    if primary.get("selected_candidate") is not None and completeness.get("odo_identity_supported_by_v3") is not True:
        reasons.append("unclear_odo_identity")
    return list(dict.fromkeys(reasons))


def _decimal_placement(text: Optional[str]) -> Optional[int]:
    if not text or "." not in text:
        return None
    return text.index(".")


def _decimal_evidence(primary: dict[str, Any], secondary: dict[str, Any],
                      v2_text: Optional[str], v3_text: Optional[str]) -> dict[str, Any]:
    v2_item = secondary.get("odometer_candidate") or {}
    v2_status = v2_item.get("decimal_status")
    v2_confidence = v2_item.get("decimal_placement_confidence")
    v2_explicit = v2_item.get("explicit_decimal_marker_supported") is True
    v2_odo_candidates = [c for c in secondary.get("all_candidates", [])
                         if c.get("field") == "odometer"]
    v2_candidate_decimal_observations = [{
        "literal": c.get("mileage_text"), "source": c.get("source"),
        "decimal_status": c.get("decimal_status"),
        "decimal_placement_confidence": c.get("decimal_placement_confidence"),
        "explicit_decimal_marker_supported": c.get("explicit_decimal_marker_supported"),
        "mechanical_precision_unverified": c.get("mechanical_precision_unverified"),
    } for c in v2_odo_candidates]
    v2_precision_unknown = bool(v2_item.get("mechanical_precision_unverified") or any(
        c.get("mechanical_precision_unverified") for c in v2_odo_candidates))
    v2_raw = secondary.get("raw_decimal_evidence", [])
    v3_raw = [{"angle": c.get("angle"), "raw_text": c.get("raw_text"),
               "normalized_mileage": c.get("normalized_mileage"),
               "ocr_confidence": c.get("ocr_confidence")}
              for c in primary.get("rotation_candidates", [])
              if "." in str(c.get("normalized_mileage") or "")
              or _DECIMAL_NUMBER_RE.search(str(c.get("raw_text") or ""))]
    placement_conflict = False
    if v2_text and v3_text:
        v2_digits, v3_digits = v2_text.replace(".", ""), v3_text.replace(".", "")
        placement_conflict = v2_digits == v3_digits and _decimal_placement(v2_text) != _decimal_placement(v3_text)
        # A recognizer that drops only the fractional wheel is still evidence
        # of an unresolved decimal disagreement, not ordinary string agreement.
        if "." in v2_text and "." not in v3_text and v3_text == v2_text.split(".", 1)[0]:
            placement_conflict = True
        if "." in v3_text and "." not in v2_text and v2_text == v3_text.split(".", 1)[0]:
            placement_conflict = True
    if v2_status == "ambiguous":
        placement_conflict = True
    if any(c.get("decimal_status") == "ambiguous" for c in v2_odo_candidates):
        placement_conflict = True
    if v2_status == "decimal" and v2_text and "." not in v2_text:
        placement_conflict = True
    if v2_status == "whole" and v2_text and "." in v2_text:
        placement_conflict = True
    if v2_precision_unknown and v2_text and "." not in v2_text:
        placement_conflict = True
    same_literal_decimal = bool(v2_text and v2_text == v3_text and "." in v2_text)
    raw_match = bool(v2_text and any(r.get("literal") == v2_text for r in v2_raw))
    v2_decimal_supported = bool(v2_explicit or (v2_status == "decimal" and v2_confidence is not None
                                                 and float(v2_confidence) >= 0.90) or raw_match)
    return {"v2_literal": v2_text, "v3_literal": v3_text,
            "v2_decimal_status": v2_status,
            "v2_decimal_placement_confidence": v2_confidence,
            "v2_explicit_decimal_marker_supported": v2_explicit,
            "v2_mechanical_precision_unverified": v2_precision_unknown,
            "v2_candidate_decimal_observations": v2_candidate_decimal_observations,
            "v2_raw_decimal_observations": v2_raw,
            "v3_rotation_decimal_observations": v3_raw,
            "v2_decimal_position": _decimal_placement(v2_text),
            "v3_decimal_position": _decimal_placement(v3_text),
            "decimal_placement_conflict": placement_conflict,
            "decimal_placement_supported_by_v2": v2_decimal_supported,
            "literal_decimal_agreement": same_literal_decimal,
            "review_required": bool(placement_conflict or (same_literal_decimal and not v2_decimal_supported)),
            "policy": "The dot is part of the mileage string. Do not infer placement from numeric equality or the diagnostic digit detector; ambiguous or conflicting placement requires review."}


def combine_evidence(primary: dict[str, Any], secondary: dict[str, Any],
                     trigger_reasons: Optional[list[str]] = None,
                     primary_runtime_ms: float = 0.0, secondary_runtime_ms: float = 0.0,
                     image_shape: Optional[tuple[int, ...]] = None) -> dict[str, Any]:
    v3_text = textual_mileage(primary.get("selected_candidate"))
    v2_odo = secondary.get("odometer_candidate")
    v2_text = v2_odo.get("mileage_text") if isinstance(v2_odo, dict) else None
    decimal_evidence = _decimal_evidence(primary, secondary, v2_text, v3_text)
    trip_values = set(secondary.get("trip_values") or [])
    identity_conflict = bool(v3_text and v3_text in trip_values and (not v2_text or v2_text != v3_text))
    if v3_text and v3_text in trip_values:
        identity_conflict = True
    if identity_conflict:
        category = "IDENTITY_CONFLICT"
    elif (decimal_evidence["decimal_placement_conflict"]
          or (decimal_evidence["literal_decimal_agreement"] and decimal_evidence["review_required"])):
        category = "CONFLICT_REVIEW"
    elif v2_text and v3_text:
        category = "AGREEMENT_CANDIDATE" if v2_text == v3_text else "CONFLICT_REVIEW"
    elif v2_text:
        category = "V2_ONLY_CANDIDATE"
    elif v3_text:
        category = "V3_ONLY_CANDIDATE"
    else:
        category = "NO_READING"

    completeness = (v3_completeness(primary, image_shape) if image_shape else
                    {"likely_incomplete": True, "rotation_conflict": False,
                     "odo_identity_supported_by_v3": False})
    identity_supported = v2_odo.get("identity_supported") if v2_odo else None
    v2_identity = bool(v2_odo and secondary.get("satisfied") is True
                       and not secondary.get("redo_required")
                       and v2_odo.get("requires_review") is False
                       and identity_supported is not False)
    sufficient = bool(category == "AGREEMENT_CANDIDATE" and v2_identity
                      and not completeness.get("likely_incomplete")
                      and not completeness.get("rotation_conflict")
                      and not decimal_evidence["review_required"]
                      and re.fullmatch(r"\d{1,10}(?:\.\d{1,2})?", v2_text or ""))
    # Provisional evidence score, not a calibrated probability. Keep this
    # separate from automatic acceptance, which remains disabled.
    candidate = (v2_text if category == "V2_ONLY_CANDIDATE" else
                 v3_text if category == "V3_ONLY_CANDIDATE" else
                 v2_text if category == "AGREEMENT_CANDIDATE" else
                 v3_text if v3_text else v2_text)
    v3_ocr = primary.get("ocr_confidence")
    v3_detector = primary.get("detector_confidence")
    digit_agreement = bool(candidate and primary.get("digit_model_reading") == candidate)
    rotation_conflict = bool(completeness.get("rotation_conflict"))
    decimal_unverified = bool(decimal_evidence["review_required"])
    identity_unverified = not v2_identity
    evidence_points = []
    if v3_ocr is not None: evidence_points.append(max(0.0, min(1.0, float(v3_ocr))))
    if v3_detector is not None: evidence_points.append(max(0.0, min(1.0, float(v3_detector))))
    if v2_text and v3_text: evidence_points.append(1.0 if v2_text == v3_text else 0.0)
    if primary.get("digit_model_reading") is not None:
        evidence_points.append(1.0 if digit_agreement else 0.0)
    provisional_score = round(100 * sum(evidence_points) / len(evidence_points), 1) if evidence_points else 0.0
    if not candidate:
        level = "unreliable"
    elif provisional_score >= 90:
        level = "high"
    elif provisional_score >= 70:
        level = "medium"
    elif provisional_score >= 40:
        level = "low"
    else:
        level = "unreliable"
    critical_conflict = bool(category in ("CONFLICT_REVIEW", "IDENTITY_CONFLICT") or
                             rotation_conflict or decimal_unverified or completeness.get("likely_incomplete"))
    auto_satisfied = bool(sufficient and level == "high" and not critical_conflict)
    if auto_satisfied:
        level = "high"
    review_required = bool(candidate and not auto_satisfied)
    redo_required = bool(not candidate or completeness.get("likely_incomplete"))
    alternatives = sorted({x for x in (v2_text, v3_text) if x and x != candidate})
    reasons = []
    if decimal_evidence["decimal_placement_conflict"]:
        reasons.append("decimal_placement_disagreement_or_ambiguous_v2_decimal_evidence")
    elif decimal_evidence["review_required"]:
        reasons.append("decimal_position_lacks_sufficient_independent_marker_evidence")
    if identity_conflict:
        reasons.append("candidate_matches_trip_reading_identity_unresolved")
    # This is an evidence candidate, never a human-verified truth label.
    # Even strong agreement remains gated from automatic correctness claims.
    return {
        "decision_category": category,
        "v2_candidate": v2_text,
        "v3_candidate": v3_text,
        "v2_candidate_field": v2_odo.get("field") if v2_odo else None,
        "v2_trip_candidates": secondary.get("trip_candidates", []),
        "v2_semantic_label_evidence": secondary.get("semantic_label_evidence", []),
        "v2_satisfied": secondary.get("satisfied"),
        "v2_status": secondary.get("status"),
        "v2_review_required": bool(secondary.get("redo_required", True)),
        "v3_status": primary.get("status"),
        "v3_rotation_candidates": primary.get("rotation_candidates", []),
        "v3_completeness": completeness,
        "decimal_evidence": decimal_evidence,
        "uncertainty_reasons": reasons,
        "trigger_reasons": trigger_reasons or [],
        "evidence_sufficient_for_candidate": sufficient,
        "accepted_as_correct": False,
        "odometerCandidate": candidate,
        "confidenceLevel": level,
        "confidenceScore": provisional_score,
        "confidenceCalibrated": False,
        "satisfied": auto_satisfied,
        "redoRequired": redo_required,
        "reviewRequired": review_required,
        "alternatives": alternatives,
        "decimalStatus": "VERIFIED" if decimal_evidence["decimal_placement_supported_by_v2"] and not decimal_unverified else "UNVERIFIED",
        "confidenceEvidence": {"v3Ocr": v3_ocr, "v3Detector": v3_detector,
                               "digitModelAgreement": digit_agreement if primary.get("digit_model_reading") is not None else None,
                               "v2V3Agreement": (v2_text == v3_text) if v2_text and v3_text else None,
                               "identityUnverified": identity_unverified,
                               "decimalUnverified": decimal_unverified,
                               "rotationConflict": rotation_conflict,
                               "cropIncomplete": bool(completeness.get("likely_incomplete"))},
        "review_required": review_required,
        "selected_candidate": (v2_text if category == "V2_ONLY_CANDIDATE" else
                               v3_text if category == "V3_ONLY_CANDIDATE" else
                               v2_text if category == "AGREEMENT_CANDIDATE" else None),
        "runtime_ms": {"v2_ms": round(float(secondary_runtime_ms), 2),
                       "v3_ms": round(float(primary_runtime_ms), 2),
                       "v5_total_ms": round(float(primary_runtime_ms + secondary_runtime_ms), 2)},
    }


class V5Ensemble:
    """Conditional V2 evidence collection and conservative candidate comparison."""
    def __init__(self, v3_pipeline: Any, v2_callback: Callable,
                 detector_weak_threshold: float = 0.35):
        self.v3_pipeline = v3_pipeline
        self.v2_callback = v2_callback
        self.detector_weak_threshold = detector_weak_threshold

    def analyze(self, image: Any) -> dict[str, Any]:
        start = time.perf_counter()
        v3_start = time.perf_counter()
        primary = self.v3_pipeline.analyze(image)
        v3_ms = (time.perf_counter() - v3_start) * 1000
        complete = v3_completeness(primary, image.shape)
        reasons = should_invoke_v2(primary, complete, self.detector_weak_threshold)
        secondary, v2_ms = {}, 0.0
        error = None
        if reasons:
            t = time.perf_counter()
            try:
                raw_v2 = self.v2_callback(image)
                secondary = raw_v2 if "odometer_candidate" in raw_v2 else v2_evidence(raw_v2)
            except Exception as exc:  # fallback failures remain explicit review evidence
                error = f"{type(exc).__name__}: {exc}"
            v2_ms = (time.perf_counter() - t) * 1000
        result = combine_evidence(primary, secondary, reasons, v3_ms, v2_ms, image.shape)
        result.update({"v3_output": primary, "v2_output": secondary if reasons else None,
                       "v2_invoked": bool(reasons), "v2_error": error,
                       "wall_runtime_ms": round((time.perf_counter() - start) * 1000, 2)})
        if error:
            result["review_required"] = True
            result["reviewRequired"] = True
            result["satisfied"] = False
            result["confidenceLevel"] = "low" if result.get("odometerCandidate") else "unreliable"
        return result
