"""Targeted recovery for mechanical drum odometers: tilt, tick merge, scratches, decimal wheels."""

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from analog_deskew import estimate_drum_tilt_angle, rotate_bound
from analysis.decimal_wheel import analyze_decimal_wheel
from analysis.reliability import geometry, rectify_candidate
from .context_filter import (
    box_bounds,
    map_box_to_original,
    orientation_landmark_score,
)
from .display_localization import propose_landmark_rois


def _clean_drum_digits(raw_text: str, allow_leading_u: bool = False) -> Tuple[Optional[str], bool]:
    txt = raw_text.strip()
    txt = re.sub(r"\s+", "", txt)
    if allow_leading_u and re.fullmatch(r"[UO0]\d{5}", txt, re.IGNORECASE):
        txt = "0" + txt[1:]
    if "/" in txt:
        parts = [p for p in re.findall(r"\d+", txt) if len(p) >= 5]
        if parts:
            txt = max(parts, key=len)
    m = re.fullmatch(r"(\d{5,7})(?:km)?", txt, re.IGNORECASE)
    if not m:
        return None, False
    return m.group(1), allow_leading_u and raw_text.strip()[0:1].upper() == "U"


def _drum_variants(raw_crop: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Bounded local enhancements on rectified drum crop for OCR."""
    gray = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 2)).apply(gray)
    # Illumination lift reduces spot glare / scratched haze on drums
    bg = cv2.GaussianBlur(gray, (0, 0), max(5.0, min(gray.shape[:2]) * 0.25))
    illum = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 14.0)) * 120.0, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(clahe, 3)
    return [
        ("drum_raw", raw_crop),
        ("drum_clahe", cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)),
        ("drum_illum", cv2.cvtColor(illum, cv2.COLOR_GRAY2BGR)),
        ("drum_med_clahe", cv2.cvtColor(med, cv2.COLOR_GRAY2BGR)),
    ]


def _evaluate_6digit_mechanical(
    digits: str,
    raw_crop: np.ndarray,
    ocr_confs: List[float],
    ori: int,
    lm_score: float,
    source: str,
    orig_box: List[List[float]],
    detections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run visual decimal verification on the un-enhanced rectified drum crop."""
    h, w = raw_crop.shape[:2]
    box = [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]]
    dw = analyze_decimal_wheel(raw_crop, box, num_digits=len(digits), detections=detections)
    ocr_mean = float(np.mean(ocr_confs))
    ocr_max = float(max(ocr_confs))
    dec_status = dw["status"]
    dec_conf = float(dw["decimalConfidence"])

    if dec_status == "decimal":
        val: Any = round(int(digits) / 10.0, 1)
        eff_conf = round(min(ocr_mean, dec_conf), 3)
        req_review = eff_conf < 0.90
    elif dec_status == "whole":
        val = int(digits)
        eff_conf = round(min(ocr_mean, dec_conf), 3)
        req_review = eff_conf < 0.90
    else:
        # Preserve ambiguity: never guess /10 silently
        val = int(digits)
        eff_conf = round(min(ocr_mean, dec_conf, 0.64), 3)
        req_review = True

    return {
        "value": val,
        "digits": digits,
        "display_digits": f"{val:.1f}" if dec_status == "decimal" else digits,
        "confidence": eff_conf,
        "ocr_confidence": round(ocr_max, 3),
        "ocr_mean": round(ocr_mean, 3),
        "agree_count": len(ocr_confs),
        "ori": ori,
        "landmark_score": lm_score,
        "explicit_odo": False,
        "source": source,
        "is_mechanical": True,
        "decimal_status": dec_status,
        "decimal_confidence": round(dec_conf, 3),
        "requires_review": req_review,
        "orig_box": orig_box,
    }


def _find_best_6digit_rectified(
    raw_crop: np.ndarray,
    recognize_txt_fn: Any,
    ori: int,
    lm_score: float,
    source: str,
    orig_box: List[List[float]],
    budget_ok_fn: Callable[[], bool],
) -> List[Dict[str, Any]]:
    """Run recognize_txt over bounded drum variants and validate visual decimal wheel."""
    if raw_crop is None or min(raw_crop.shape[:2]) < 14:
        return []
    variants = _drum_variants(raw_crop)
    res = recognize_txt_fn([v for _, v in variants])
    txts = getattr(res, "txts", None) or []
    scores = getattr(res, "scores", None) or []

    grouped: Dict[str, List[float]] = {}
    for txt, sc in zip(txts, scores):
        if float(sc) < 0.72:
            continue
        dig, _ = _clean_drum_digits(str(txt), allow_leading_u=True)
        if dig and len(dig) == 6:
            grouped.setdefault(dig, []).append(float(sc))

    out = []
    for dig, confs in grouped.items():
        if not budget_ok_fn():
            break
        out.append(_evaluate_6digit_mechanical(dig, raw_crop, confs, ori, lm_score, source, orig_box))
    return out


def recover_mechanical_candidates(
    oriented_frames: Dict[int, np.ndarray],
    orig_shape: Tuple[int, ...],
    cached_detections: Dict[int, List[Dict[str, Any]]],
    ranked_orientations: List[int],
    run_ocr_fn: Callable[[np.ndarray], List[Dict[str, Any]]],
    recognize_txt_fn: Any,
    budget_ok_fn: Callable[[], bool],
) -> List[Dict[str, Any]]:
    """Recover mechanical odometer candidates (tick split, decimal wheel, scratches, tilted drums)."""
    results: List[Dict[str, Any]] = []

    for ori in ranked_orientations[:2]:
        if not budget_ok_fn():
            break
        frame = oriented_frames[ori]
        dets = cached_detections.get(ori) or []
        lm_score = orientation_landmark_score(dets, frame.shape[0])

        # 1. Inspect numeric/scratched-U detections in this upright/candidate orientation
        for d in dets:
            if not budget_ok_fn():
                break
            raw_txt = (d.get("text") or "").strip()
            has_slash_tick = "/" in raw_txt and any(p.isdigit() and len(p) >= 5 for p in raw_txt.split("/"))
            # Fix U59776 / U5977 type leading-0 scratch distortion on drums
            dig, _ = _clean_drum_digits(raw_txt, allow_leading_u=True)
            if not dig:
                # Also accept 4-5 digit partial seed on dial to extend left/right
                m_short = re.fullmatch(r"[UO]?\d{4,5}", raw_txt.replace(" ", ""), re.I)
                if not m_short:
                    continue
                dig = m_short.group(0).lstrip("Uu")

            x1, y1, x2, y2 = box_bounds(d["box"])
            bw, bh = x2 - x1, y2 - y1
            if bw <= bh * 1.15:
                continue
            orig_box = map_box_to_original(d["box"], ori, orig_shape[1], orig_shape[0])
            fake_cand = {"box": d["box"], "digits": len(dig), "raw": dig}

            # Case A: Speedo / gear-tick prefix merge ('40/256911' or '256868' or '290365')
            if has_slash_tick or (len(dig) == 6 and dig[0] in ("1", "2", "3", "4")):
                for left_trim, right_ext in ((-0.12, 0.25), (-0.16, 0.34), (-0.08, 0.22)):
                    crop = rectify_candidate(frame, fake_cand, left_pad=left_trim, right_pad=right_ext, vertical_pad=0.06)
                    if crop is None or not budget_ok_fn():
                        continue
                    results.extend(_find_best_6digit_rectified(
                        crop, recognize_txt_fn, ori, lm_score, "mech_tick_right_shift", orig_box, budget_ok_fn
                    ))

            # Case B: Missing leading digit ('8504' -> '185043') or direct clean drum rectification
            pad_configs = (
                ((0.28, 0.35), (0.35, 0.25)) if len(dig) <= 5
                else ((0.03, 0.03), (0.14, 0.04))
            )
            for lpad, rpad in pad_configs:
                crop = rectify_candidate(frame, fake_cand, left_pad=lpad, right_pad=rpad, vertical_pad=0.08)
                if crop is None or not budget_ok_fn():
                    continue
                results.extend(_find_best_6digit_rectified(
                    crop, recognize_txt_fn, ori, lm_score, "mech_drum_rectify", orig_box, budget_ok_fn
                ))

        # 2. Tilted dial or missed drum in full OCR (e.g. ODO V 15 tilted 60 deg, od63 scratched)
        dial_rois = propose_landmark_rois(frame, dets)
        for roi in dial_rois:
            if not budget_ok_fn():
                break
            if roi["kind"] not in ("dial_interior", "lcd"):
                continue
            rx1, ry1, rx2, ry2 = roi["bounds"]
            sub = frame[ry1:ry2, rx1:rx2]
            if min(sub.shape[:2]) < 24:
                continue
            est = estimate_drum_tilt_angle(sub)
            angles = [a for a in ([est] if est is not None and abs(est) >= 3.0 else []) + [-25.0, 25.0] if a is not None]
            for ang in angles[:2]:
                if not budget_ok_fn():
                    break
                rot_sub = rotate_bound(sub, ang)
                # Upscale and enhance lightly for full sub-OCR detection of tilted box
                rh, rw = rot_sub.shape[:2]
                scale = min(2.0, 640.0 / max(rh, rw))
                up = cv2.resize(rot_sub, (max(16, int(rw * scale)), max(16, int(rh * scale))), interpolation=cv2.INTER_CUBIC)
                g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
                clahe_bgr = cv2.cvtColor(cv2.createCLAHE(2.4, (8, 8)).apply(g), cv2.COLOR_GRAY2BGR)
                sub_dets = run_ocr_fn(clahe_bgr)
                for sd in sub_dets:
                    sdig, _ = _clean_drum_digits(sd["text"], allow_leading_u=True)
                    if not sdig or len(sdig) < 5:
                        continue
                    sx1, sy1, sx2, sy2 = box_bounds(sd["box"])
                    # Map detection back to raw `up` image for un-enhanced decimal_wheel verification
                    crop = rectify_candidate(up, {"box": sd["box"], "digits": len(sdig), "raw": sdig}, left_pad=0.05, right_pad=0.05, vertical_pad=0.06)
                    if crop is None or not budget_ok_fn():
                        continue
                    roi_orig_box = map_box_to_original(
                        [[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]], ori, orig_shape[1], orig_shape[0]
                    )
                    if len(sdig) == 6:
                        results.extend(_find_best_6digit_rectified(
                            crop, recognize_txt_fn, ori, lm_score, f"mech_tilt_{ang:g}", roi_orig_box, budget_ok_fn
                        ))
                    elif len(sdig) == 5:
                        # Try slightly wider right extension for clipped tenths wheel
                        ext_crop = rectify_candidate(up, {"box": sd["box"], "digits": 5, "raw": sdig}, left_pad=0.05, right_pad=0.35, vertical_pad=0.06)
                        if ext_crop is not None and budget_ok_fn():
                            results.extend(_find_best_6digit_rectified(
                                ext_crop, recognize_txt_fn, ori, lm_score, f"mech_tilt_ext_{ang:g}", roi_orig_box, budget_ok_fn
                            ))

    return results
