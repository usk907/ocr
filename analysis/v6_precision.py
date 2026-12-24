"""Offline V6 precision and abstention layer over saved V2/V3 evidence."""
from __future__ import annotations

from typing import Any

from analysis.decimal_wheel import analyze_decimal_wheel
from analysis.v5_ensemble import combine_evidence, v2_evidence, v3_completeness


def classify_display(image: Any, v3: dict[str, Any], v2: dict[str, Any]) -> dict[str, Any]:
    """Classify from visual/wheel structure; OCR length is not a feature."""
    wheel = None
    box = v3.get("selected_bbox")
    detections = v3.get("digit_detections") or []
    if image is not None and box:
        # Existing wheel analyzer accepts a quadrilateral plus the V3 digit boxes.
        x1, y1, x2, y2 = map(float, box)
        quad = [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
        try:
            wheel = analyze_decimal_wheel(image, quad, detections)
        except Exception as exc:
            wheel = {"status":"unavailable", "reason":type(exc).__name__}
    dtype = "UNKNOWN"
    if wheel and wheel.get("status") in ("decimal", "whole"):
        dtype = "MECHANICAL"
    else:
        labels = " ".join(str(x.get("text", "")) for x in (v2.get("semantic_label_evidence") or []))
        if any(token in labels.upper() for token in ("ODO", "TOTAL")) and not wheel:
            dtype = "DIGITAL"
    return {"displayType":dtype,"wheelEvidence":wheel,"classificationReviewRequired":dtype=="UNKNOWN"}


def analyze_v6(image: Any, v3: dict[str, Any], v2_response: dict[str, Any] | None = None) -> dict[str, Any]:
    secondary = v2_evidence(v2_response or {})
    primary = v3 if isinstance(v3, dict) else {}
    base = combine_evidence(primary, secondary, image_shape=getattr(image,"shape",None))
    classification = classify_display(image, primary, secondary)
    raw = primary.get("selected_candidate")
    wheel = classification.get("wheelEvidence") or {}
    status = base.get("decision_category", "NO_READING")
    interpreted = None
    tenths = None
    if classification["displayType"] == "MECHANICAL" and raw:
        digits = str(raw).replace(".", "")
        if wheel.get("status") == "decimal" and len(digits) >= 2:
            tenths = digits[:-1] + "." + digits[-1]
            interpreted = tenths
        else:
            status = "DECIMAL_UNVERIFIED"
    elif classification["displayType"] == "UNKNOWN":
        status = "REVIEW_REQUIRED"
    completeness = base.get("v3_completeness", {})
    if completeness.get("likely_incomplete"):
        status = "INCOMPLETE_CROP"
    if not base.get("odometerCandidate"):
        status = "NO_READING"
    if base.get("decision_category") in ("CONFLICT_REVIEW", "IDENTITY_CONFLICT"):
        status = "DIGIT_SEQUENCE_CONFLICT" if base.get("v2_candidate") != base.get("v3_candidate") else "REVIEW_REQUIRED"
    accepted = bool(base.get("satisfied") and classification["displayType"] != "UNKNOWN"
                    and status == "AGREEMENT_CANDIDATE")
    if status == "NO_READING": action = "RETAKE_REQUIRED"
    elif accepted: action = "HIGH_EVIDENCE_CANDIDATE"
    elif status == "DECIMAL_UNVERIFIED": action = status
    elif completeness.get("likely_incomplete"): action = "RETAKE_REQUIRED"
    else: action = "REVIEW_REQUIRED"
    return {**base, **classification,"rawWheelDigits":str(raw).replace(".","") if raw else None,
            "interpretedMileage":interpreted,"tenthsWheelCandidate":tenths,
            "decimalStatus":wheel.get("status","UNVERIFIED").upper(),
            "v6Status":status,"decision":action,"automaticAcceptance":accepted,
            "v6Evidence":{"v2":base.get("v2_candidate"),"v3":base.get("v3_candidate"),
                          "rotationCandidates":primary.get("rotation_candidates",[]),
                          "digitDetections":primary.get("digit_detections",[]),
                          "odoTripEvidence":secondary.get("semantic_label_evidence",[]),
                          "completeness":completeness}}
