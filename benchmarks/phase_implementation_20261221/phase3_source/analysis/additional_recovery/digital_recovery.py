"""Targeted recovery for faint, oblique, glare-washed, or rotated digital LCD odometers."""

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .context_filter import (
    CLOCK_RE,
    CLOCK_AMPM_SPACE_RE,
    box_bounds,
    candidate_is_clock_like,
    detect_clocks_in_detections,
    map_box_to_original,
    orientation_landmark_score,
)
from .display_localization import propose_landmark_rois, propose_visual_enclosures

NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9.])(\d[\d\s]{1,7}(?:\.\d)?)\s*(?:k|km)?\b", re.IGNORECASE)


def _normalize_digital_token(raw_txt: str, detections: List[Dict[str, Any]]) -> Tuple[Optional[str], bool]:
    """Normalize spaced LCD thousands like '172 159' or trailing clipped '11773k'."""
    txt = raw_txt.strip()
    if CLOCK_RE.search(txt) or CLOCK_AMPM_SPACE_RE.search(txt):
        return None, False
    m = re.fullmatch(r"(\d{1,3})\s+(\d{3})", txt)
    if m:
        txt = m.group(1) + m.group(2)
    m_k = re.fullmatch(r"(\d{4,6})\s*k(?:m)?", txt, re.IGNORECASE)
    if m_k:
        return m_k.group(1), True
    m_num = re.fullmatch(r"(\d{3,6}(?:\.\d)?)", txt)
    if not m_num:
        return None, False
    digits = m_num.group(1)
    # 3-digit odometer only allowed if explicitly labelled TOTAL or ODO nearby
    has_odo = any(re.search(r"\b(ODO|TOTAL)\b", d.get("text", ""), re.I) for d in detections)
    if len(digits.replace(".", "")) == 3 and not has_odo:
        return None, False
    return digits, has_odo


def _make_digital_variants(crop: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Produce bounded illumination-normalized, CLAHE, and inverted crop variants."""
    ch, cw = crop.shape[:2]
    scale = max(1.0, min(3.0, 260.0 / max(ch, 1))) if ch < 120 else 1.0
    if scale != 1.0:
        crop = cv2.resize(crop, (max(16, int(cw * scale)), max(16, int(ch * scale))), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (0, 0), max(5.0, min(gray.shape[:2]) * 0.18))
    norm = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 12.0)) * 128.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(6, 2)).apply(norm)
    inv_clahe = 255 - clahe
    return [
        ("crop_raw", crop),
        ("crop_norm_clahe", cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)),
        ("crop_inv_clahe", cv2.cvtColor(inv_clahe, cv2.COLOR_GRAY2BGR)),
    ]


def recover_digital_candidates(
    oriented_frames: Dict[int, np.ndarray],
    orig_shape: Tuple[int, ...],
    cached_detections: Dict[int, List[Dict[str, Any]]],
    ranked_orientations: List[int],
    run_ocr_fn: Callable[[np.ndarray], List[Dict[str, Any]]],
    budget_ok_fn: Callable[[], bool],
) -> List[Dict[str, Any]]:
    """Search landmark and visual-enclosure LCD ROIs on top upright orientations."""
    results: List[Dict[str, Any]] = []
    # Check existing clocks across all cached orientations mapped to original image
    all_clocks: List[Dict[str, Any]] = []
    for ori, dets in cached_detections.items():
        all_clocks.extend(detect_clocks_in_detections(dets, oriented_frames[ori].shape[:2], ori_idx=ori, orig_shape=orig_shape))

    for ori in ranked_orientations[:2]:
        if not budget_ok_fn():
            break
        frame = oriented_frames[ori]
        dets = cached_detections.get(ori) or []
        lm_score = orientation_landmark_score(dets, frame.shape[0])

        # 1. Check already-detected spaced/k-suffixed/3-digit tokens in this orientation's detections
        for d in dets:
            txt = (d.get("text") or "").strip()
            norm, explicit_odo = _normalize_digital_token(txt, dets)
            if not norm:
                continue
            orig_box = map_box_to_original(d["box"], ori, orig_shape[1], orig_shape[0])
            if candidate_is_clock_like({}, norm.replace(".", ""), dets, all_clocks, orig_box):
                continue
            # Also crop slightly wider around the token (catches thin leading '1' like od65 '77062' -> '177062' or '11773k')
            x1, y1, x2, y2 = box_bounds(d["box"])
            bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
            fh, fw = frame.shape[:2]
            cx1 = max(0, int(x1 - bw * 0.45))
            cy1 = max(0, int(y1 - bh * 0.55))
            cx2 = min(fw, int(x2 + bw * 0.25))
            cy2 = min(fh, int(y2 + bh * 0.55))
            crop = frame[cy1:cy2, cx1:cx2]
            if min(crop.shape[:2]) >= 12 and budget_ok_fn():
                sub_hits = []
                for vname, var in _make_digital_variants(crop):
                    vdets = run_ocr_fn(var)
                    for vd in vdets:
                        vnorm, v_exp = _normalize_digital_token(vd["text"], vdets + dets)
                        if vnorm:
                            sub_hits.append((vnorm, float(vd["confidence"]), v_exp or explicit_odo, vname))
                if sub_hits:
                    by_val: Dict[str, List[float]] = {}
                    for vnorm, vconf, _, _ in sub_hits:
                        by_val.setdefault(vnorm, []).append(vconf)
                    for vnorm, confs in by_val.items():
                        val = float(vnorm) if "." in vnorm else int(vnorm)
                        results.append({
                            "value": val,
                            "digits": vnorm,
                            "confidence": round(min(0.95, float(np.mean(confs))), 3),
                            "ocr_confidence": round(max(confs), 3),
                            "agree_count": len(confs),
                            "ori": ori,
                            "landmark_score": lm_score,
                            "explicit_odo": explicit_odo or any(x[2] for x in sub_hits if x[0] == vnorm),
                            "source": "digital_token_pad_crop",
                            "is_mechanical": False,
                            "decimal_status": "explicit" if "." in vnorm else "whole",
                            "decimal_confidence": 0.96 if "." in vnorm else 0.92,
                            "orig_box": orig_box,
                        })

        # 2. Scan landmark and visual enclosure ROIs
        rois = propose_landmark_rois(frame, dets)
        if not rois:
            rois = propose_visual_enclosures(frame)
        else:
            rois = (rois + propose_visual_enclosures(frame))[:4]

        for roi in rois:
            if not budget_ok_fn():
                break
            x1, y1, x2, y2 = roi["bounds"]
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 16:
                continue
            hits_in_roi = []
            has_trip_only = False
            for vname, var in _make_digital_variants(crop):
                if not budget_ok_fn():
                    break
                vdets = run_ocr_fn(var)
                roi_clocks = detect_clocks_in_detections(vdets, var.shape[:2])
                if any(re.search(r"\bTRIP\b", vd.get("text", ""), re.I) for vd in vdets) and not any(
                    re.search(r"\b(ODO|TOTAL)\b", vd.get("text", ""), re.I) for vd in vdets + dets
                ):
                    has_trip_only = True
                for vd in vdets:
                    vnorm, v_exp = _normalize_digital_token(vd["text"], vdets + dets)
                    if not vnorm:
                        continue
                    if candidate_is_clock_like({}, vnorm.replace(".", ""), vdets + dets, all_clocks + roi_clocks):
                        continue
                    # Never promote decimal reading inside a TRIP-only LCD region as odometer
                    if "." in vnorm and has_trip_only and not v_exp:
                        continue
                    hits_in_roi.append((vnorm, float(vd["confidence"]), v_exp, vname))
            if hits_in_roi:
                by_val = {}
                for vnorm, vconf, v_exp, _ in hits_in_roi:
                    by_val.setdefault(vnorm, []).append((vconf, v_exp))
                for vnorm, items in by_val.items():
                    confs = [it[0] for it in items]
                    exp_flag = any(it[1] for it in items)
                    val = float(vnorm) if "." in vnorm else int(vnorm)
                    roi_box_orig = map_box_to_original(
                        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], ori, orig_shape[1], orig_shape[0]
                    )
                    results.append({
                        "value": val,
                        "digits": vnorm,
                        "confidence": round(min(0.95, float(np.mean(confs))), 3),
                        "ocr_confidence": round(max(confs), 3),
                        "agree_count": len(confs),
                        "ori": ori,
                        "landmark_score": lm_score,
                        "explicit_odo": exp_flag,
                        "source": f"digital_{roi['source']}",
                        "is_mechanical": False,
                        "decimal_status": "explicit" if "." in vnorm else "whole",
                        "decimal_confidence": 0.96 if "." in vnorm else 0.92,
                        "orig_box": roi_box_orig,
                    })

    return results
