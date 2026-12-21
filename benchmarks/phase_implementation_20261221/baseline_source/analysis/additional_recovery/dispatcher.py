"""Bounded dispatcher for isolated additive odometer recovery."""

from contextvars import ContextVar
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from parsers.odometer import confidence_level
from .candidate_verification import verify_and_select_replacement
from .context_filter import (
    best_upright_orientation_scores,
    candidate_is_clock_like,
    detect_clocks_in_detections,
    orientation_landmark_score,
    rotate_image_by_code,
)
from .digital_recovery import recover_digital_candidates
from .mechanical_recovery import recover_mechanical_candidates
from .recovery_eligibility import assess_recovery_eligibility
from .display_type import DisplayType, classify_odometer_display

LAST_AUDIT: ContextVar[Optional[Dict[str, Any]]] = ContextVar("OCR_ADDITIONAL_RECOVERY_AUDIT", default=None)
_LAST_AUDIT_SYNC: Optional[Dict[str, Any]] = None


def _set_audit(audit: Optional[Dict[str, Any]]) -> None:
    global _LAST_AUDIT_SYNC
    _LAST_AUDIT_SYNC = audit
    LAST_AUDIT.set(audit)


def is_additional_recovery_enabled() -> bool:
    return os.getenv("OCR_ADDITIONAL_RECOVERY", "0") == "1"


def is_additional_recovery_shadow() -> bool:
    return os.getenv("OCR_ADDITIONAL_RECOVERY_SHADOW", "0") == "1"


def consume_last_audit() -> Optional[Dict[str, Any]]:
    global _LAST_AUDIT_SYNC
    val = LAST_AUDIT.get()
    if val is None:
        val = _LAST_AUDIT_SYNC
    _LAST_AUDIT_SYNC = None
    LAST_AUDIT.set(None)
    return val


def _infer_ori_from_pass_name(pass_used: str) -> int:
    s = str(pass_used or "")
    if "rotated_90_cw" in s:
        return 1
    if "rotated_90_ccw" in s:
        return 2
    if "rotated_180" in s:
        return 3
    return 0


def _build_recovered_extracted(
    orig_extracted: Dict[str, Any],
    proposed: Dict[str, Any],
) -> Dict[str, Any]:
    """Build updated extracted dict preserving unit/trip telemetry without inflating confidence."""
    out = dict(orig_extracted)
    val = proposed["value"]
    ocr_conf = float(proposed.get("ocr_confidence") or proposed.get("confidence") or 0.0)
    raw_conf = float(proposed.get("confidence") or 0.0)
    dec_status = proposed.get("decimal_status")
    dec_conf = proposed.get("decimal_confidence")

    # Calibrated recovery ceiling: recovered overrides keep requiresReview=True unless
    # corroborated cleanly across >= 3 reads with high OCR and decimal confidence.
    corroborated_high = (
        int(proposed.get("agree_count") or 0) >= 3
        and ocr_conf >= 0.92
        and (dec_conf is None or float(dec_conf) >= 0.92)
        and dec_status != "ambiguous"
        and not (proposed.get("explicit_odo") and len(str(proposed.get("digits", ""))) <= 3)
    )
    if corroborated_high:
        final_conf = round(min(0.95, raw_conf), 3)
        lvl = confidence_level(final_conf)
        req_review = lvl != "high"
    else:
        final_conf = round(min(0.88, raw_conf), 3)
        lvl = "medium" if final_conf >= 0.70 else "low"
        req_review = True

    field_obj: Dict[str, Any] = {
        "value": val,
        "confidence": final_conf,
        "level": lvl,
        "ocrConfidence": round(ocr_conf, 3),
        "requiresReview": req_review,
        "recoveryApplied": True,
        "recoverySource": proposed.get("source"),
    }
    if dec_conf is not None and proposed.get("is_mechanical"):
        field_obj["decimalPlacementConfidence"] = round(float(dec_conf), 3)
    if dec_status is not None and proposed.get("is_mechanical"):
        field_obj["decimalStatus"] = dec_status

    out["odometer"] = field_obj
    out["_clipped"] = False
    # If baseline misread an odometer as a high-conf tiny decimal trip (e.g. 1.25 from 12571.4), clear false trip
    if isinstance(out.get("trip"), dict) and orig_extracted.get("odometer") is None:
        trip_val = out["trip"].get("value")
        if trip_val is not None and str(trip_val).replace(".", "") in str(proposed.get("digits", "")):
            out["trip"] = None
    return out


def run_additional_recovery(
    img: np.ndarray,
    detections: List[Dict[str, Any]],
    extracted: Dict[str, Any],
    pass_used: str,
    lighting: str,
    run_ocr_fn: Callable[[np.ndarray], List[Dict[str, Any]]],
    recognize_txt_fn: Any,
    source_frames: Optional[Callable[[int], np.ndarray]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    """Run bounded additive recovery when enabled or in shadow mode."""
    enabled = is_additional_recovery_enabled()
    shadow = is_additional_recovery_shadow()
    if not (enabled or shadow):
        return detections, extracted, pass_used

    t0 = time.perf_counter()
    budget_sec = float(os.getenv("OCR_ADDITIONAL_RECOVERY_BUDGET_SEC", "2.8"))
    max_ocr_calls = int(os.getenv("OCR_ADDITIONAL_RECOVERY_MAX_OCR_CALLS", "18"))
    call_counter = {"count": 0}
    stage_counter = {"digital": 0, "mechanical": 0}

    def budget_ok() -> bool:
        return (time.perf_counter() - t0) < budget_sec and call_counter["count"] < max_ocr_calls

    def tracked_run_ocr(frame: np.ndarray) -> List[Dict[str, Any]]:
        if not budget_ok():
            return []
        call_counter["count"] += 1
        return run_ocr_fn(frame)

    def tracked_rec_txt(imgs: List[np.ndarray]) -> Any:
        if not budget_ok():
            class _Empty:
                txts = []
                scores = []
            return _Empty()
        call_counter["count"] += len(imgs)
        return recognize_txt_fn(imgs)

    eligible, elig_reasons = assess_recovery_eligibility(detections, extracted, pass_used, img.shape)
    if not eligible:
        _set_audit({
            "triggered": False,
            "reasons": [],
            "decision": "skip_not_eligible",
            "applied": False,
            "shadow": shadow and not enabled,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        return detections, extracted, pass_used

    # Build lightweight oriented views reusing native/resized frames safely
    oriented_frames: Dict[int, np.ndarray] = {}
    for ori in (0, 1, 2, 3):
        oriented_frames[ori] = rotate_image_by_code(img, ori)

    chosen_ori = _infer_ori_from_pass_name(pass_used)
    cached_dets: Dict[int, List[Dict[str, Any]]] = {}
    if "region" not in str(pass_used) and "deskew" not in str(pass_used):
        cached_dets[chosen_ori] = detections

    cached_dets, ranked_oris = best_upright_orientation_scores(oriented_frames, tracked_run_ocr, cached_dets)
    chosen_score = orientation_landmark_score(cached_dets.get(chosen_ori, detections), oriented_frames[chosen_ori].shape[0])
    top_ori = ranked_oris[0]
    top_score = orientation_landmark_score(cached_dets[top_ori], oriented_frames[top_ori].shape[0])

    # Cross-orientation clock & upside-down checks on existing baseline
    orig_odo = extracted.get("odometer") if isinstance(extracted.get("odometer"), dict) else None
    orig_raw = str(orig_odo.get("value")).replace(".", "") if orig_odo and orig_odo.get("value") is not None else ""
    all_clocks: List[Dict[str, Any]] = []
    for ori_k, ori_dets in cached_dets.items():
        all_clocks.extend(detect_clocks_in_detections(ori_dets, oriented_frames[ori_k].shape[:2], ori_idx=ori_k, orig_shape=img.shape))
    baseline_is_clock = bool(orig_odo and candidate_is_clock_like(orig_odo, orig_raw, detections, all_clocks))
    baseline_upside_down = bool(
        orig_odo
        and top_ori != chosen_ori
        and top_score >= chosen_score + 1.5
        and abs(top_ori - chosen_ori) in (1, 2, 3)
    )

    display_type = classify_odometer_display(oriented_frames.get(chosen_ori, img), detections, extracted)
    # Stage quotas keep either method from starving the other. Unknown displays
    # get equal shares; a strong display cue prioritizes its corresponding path.
    total_budget = max_ocr_calls
    if display_type == DisplayType.MECHANICAL:
        quotas = {"mechanical": max(1, int(total_budget * 0.65)), "digital": max(1, total_budget - int(total_budget * 0.65))}
    elif display_type == DisplayType.DIGITAL:
        quotas = {"digital": max(1, int(total_budget * 0.65)), "mechanical": max(1, total_budget - int(total_budget * 0.65))}
    else:
        quotas = {"digital": max(1, total_budget // 2), "mechanical": max(1, total_budget - total_budget // 2)}

    active_stage = {"name": None}
    def stage_budget_ok():
        name = active_stage["name"]
        return budget_ok() and name is not None and stage_counter[name] < quotas[name]

    def stage_run_ocr(frame):
        if not stage_budget_ok():
            return []
        stage_counter[active_stage["name"]] += 1
        return tracked_run_ocr(frame)

    def stage_rec_txt(imgs):
        if not stage_budget_ok() or stage_counter[active_stage["name"]] + len(imgs) > quotas[active_stage["name"]]:
            class _Empty:
                txts = []
                scores = []
            return _Empty()
        stage_counter[active_stage["name"]] += len(imgs)
        return tracked_rec_txt(imgs)

    candidates: List[Dict[str, Any]] = []
    try:
        if budget_ok() and display_type != DisplayType.MECHANICAL:
            active_stage["name"] = "digital"
            candidates.extend(
                recover_digital_candidates(
                    oriented_frames, img.shape, cached_dets, ranked_oris, stage_run_ocr, stage_budget_ok
                )
            )
        if budget_ok() and display_type != DisplayType.DIGITAL:
            active_stage["name"] = "mechanical"
            candidates.extend(
                recover_mechanical_candidates(
                    oriented_frames, img.shape, cached_dets, ranked_oris, stage_run_ocr, stage_rec_txt, stage_budget_ok
                )
            )
        # If a confident route's preferred method found no usable candidate,
        # spend its reserved remainder on the alternate bounded method.
        if not candidates and budget_ok():
            active_stage["name"] = "mechanical" if display_type == DisplayType.DIGITAL else "digital"
            if active_stage["name"] == "mechanical":
                candidates.extend(recover_mechanical_candidates(oriented_frames, img.shape, cached_dets, ranked_oris, stage_run_ocr, stage_rec_txt, stage_budget_ok))
            else:
                candidates.extend(recover_digital_candidates(oriented_frames, img.shape, cached_dets, ranked_oris, stage_run_ocr, stage_budget_ok))
    except Exception as exc:
        _set_audit({
            "triggered": True,
            "reasons": elig_reasons,
            "decision": "exception_fallback",
            "error": f"{type(exc).__name__}: {exc}",
            "applied": False,
            "shadow": shadow and not enabled,
            "ocr_calls": call_counter["count"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        return detections, extracted, pass_used

    gate = verify_and_select_replacement(
        candidates, extracted, detections, pass_used, elig_reasons, baseline_is_clock, baseline_upside_down
    )

    audit = {
        "triggered": True,
        "reasons": elig_reasons,
        "baseline_value": orig_odo.get("value") if orig_odo else None,
        "baseline_is_clock": baseline_is_clock,
        "baseline_upside_down": baseline_upside_down,
        "decision": gate["decision"],
        "gate_reason": gate["reason"],
        "proposed_value": (gate.get("proposed") or {}).get("value"),
        "proposed_source": (gate.get("proposed") or {}).get("source"),
        "proposed_conf": (gate.get("proposed") or {}).get("confidence"),
        "proposed_decimal_status": (gate.get("proposed") or {}).get("decimal_status"),
        "candidates_considered": gate.get("candidates_considered", 0),
        "ocr_calls": call_counter["count"],
        "display_type": display_type.value,
        "stage_ocr_calls": dict(stage_counter),
        "stage_quotas": quotas,
        "budget_exhausted": not budget_ok(),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "applied": False,
        "shadow": shadow and not enabled,
    }

    if not enabled:
        print(f"[OCR-ADD-REC-SHADOW] decision={gate['decision']} proposed={audit['proposed_value']} reason={gate['reason']}", flush=True)
        _set_audit(audit)
        return detections, extracted, pass_used

    if gate["decision"] == "replace_baseline" and gate.get("proposed"):
        new_extracted = _build_recovered_extracted(extracted, gate["proposed"])
        audit["applied"] = True
        _set_audit(audit)
        new_pass = f"{pass_used}+addrec_{gate['proposed']['source']}"
        new_dets = list(detections) + [{
            "text": str(gate["proposed"]["value"]),
            "confidence": float(gate["proposed"]["ocr_confidence"]),
            "box": gate["proposed"].get("orig_box") or [[0, 0], [10, 0], [10, 10], [0, 10]],
        }]
        return new_dets, new_extracted, new_pass

    if gate["decision"] == "clear_false_baseline":
        new_extracted = dict(extracted, odometer=None)
        audit["applied"] = True
        _set_audit(audit)
        return detections, new_extracted, f"{pass_used}+addrec_cleared"

    _set_audit(audit)
    return detections, extracted, pass_used
