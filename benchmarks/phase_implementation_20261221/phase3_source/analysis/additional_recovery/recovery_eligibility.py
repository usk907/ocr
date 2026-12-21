"""Eligibility check determining when additional recovery should run."""

from typing import Any, Dict, List, Optional, Tuple

from .context_filter import (
    best_upright_orientation_scores,
    candidate_is_clock_like,
    detect_clocks_in_detections,
)


def _has_speedo_merge_risk(detections: List[Dict[str, Any]], odo_raw: str) -> bool:
    """Detect dial detections like '40/256911' where inner gear tick 1-4 merges with odo."""
    for d in detections:
        txt = (d.get("text") or "").strip()
        if "/" in txt and any(part.isdigit() and len(part) >= 6 for part in txt.split("/")):
            return True
    if odo_raw.isdigit() and len(odo_raw) == 6 and odo_raw[0] in ("1", "2", "3", "4"):
        # Only suspicious when speedo ticks are present alongside a 6-digit integer
        ticks = sum(
            1 for d in detections
            if (d.get("text") or "").strip().isdigit()
            and (d.get("text") or "").strip() in {"20", "40", "60", "80", "100", "120", "140"}
        )
        if ticks >= 3:
            return True
    return False


def assess_recovery_eligibility(
    detections: List[Dict[str, Any]],
    extracted: Dict[str, Any],
    pass_used: str,
    image_shape: Tuple[int, ...],
) -> Tuple[bool, List[str]]:
    """Return (eligible, reasons) without mutating inputs."""
    reasons: List[str] = []
    odo = extracted.get("odometer")
    trip = extracted.get("trip")

    if not isinstance(odo, dict) or odo.get("value") is None:
        reasons.append("missing_odometer")
        if isinstance(trip, dict) and trip.get("value") is not None:
            reasons.append("trip_present_without_odometer")
        return True, reasons

    val = odo.get("value")
    conf = float(odo.get("confidence") or 0.0)
    level = odo.get("level")
    dec_status = odo.get("decimalStatus")
    dec_conf = odo.get("decimalPlacementConfidence")
    ocr_conf = float(odo.get("ocrConfidence") or conf)
    raw_digits = str(val).replace(".", "")

    if extracted.get("_clipped"):
        reasons.append("clipped_odometer")
    if dec_status == "ambiguous":
        reasons.append("ambiguous_decimal_wheel")
    if level == "low" or conf < 0.70:
        reasons.append("low_confidence")

    # Clocks / short unlabelled numbers
    clocks = detect_clocks_in_detections(detections, image_shape[:2] if len(image_shape) >= 2 else None)
    if candidate_is_clock_like(odo, raw_digits, detections, clocks):
        reasons.append("clock_confusion_risk")

    if isinstance(val, (int, float)) and float(val).is_integer() and len(str(int(val))) <= 4:
        has_odo_label = any(
            kw in (d.get("text") or "").upper()
            for d in detections
            for kw in ("ODO", "TOTAL")
        )
        if not has_odo_label:
            reasons.append("short_unlabelled_odometer")

    # Mechanical 6-digit integer lacking verified whole/decimal status or low visual confidence
    has_dial = sum(
        1 for d in detections
        if (d.get("text") or "").strip().isdigit()
        and (d.get("text") or "").strip() in {"20", "40", "60", "80", "100", "120", "140"}
    ) >= 2 or "region" in str(pass_used) or "deskew" in str(pass_used)

    if (
        isinstance(val, (int, float))
        and float(val).is_integer()
        and len(str(int(val))) == 6
        and has_dial
        and (dec_status is None or (dec_conf is not None and float(dec_conf) < 0.90))
    ):
        reasons.append("unverified_6digit_mechanical_scale")

    if _has_speedo_merge_risk(detections, raw_digits) and level != "high":
        reasons.append("speedo_gear_tick_merge_risk")

    # Orientation landmark check: trigger when chosen pass isn't already clean 'high' or uses non-original orientation
    if level != "high":
        if "rotated_180" in str(pass_used) or "rotated_90_ccw" in str(pass_used) or "rotated_90_cw" in str(pass_used):
            reasons.append("rotated_non_high_confidence")
        if ocr_conf < 0.88:
            reasons.append("low_ocr_recognition")
        if len(raw_digits) == 5 and isinstance(val, (int, float)) and float(val).is_integer() and conf < 0.88:
            reasons.append("five_digit_medium_check_prefix_and_wheel")
        if "region" in str(pass_used) and dec_status == "decimal" and conf < 0.80:
            reasons.append("weak_region_decimal")

    # If still only 'high' confidence with requiresReview=False and none of the structural triggers fired, preserve baseline
    if not reasons and level == "high" and not odo.get("requiresReview"):
        return False, []

    # Avoid unnecessary processing on clean medium decimal/whole controls that already agree with upright dial unless needed
    if not reasons:
        return False, []

    return True, reasons
