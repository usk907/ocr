"""Context-aware filtering: clock exclusion, upright dashboard anchors, and trip guards."""

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

CLOCK_RE = re.compile(
    r"(?:^|[^0-9])([01]?\d|2[0-3])\s*[:\.]\s*([0-5]\d)(?:\s*(?:am|pm))?(?:[^0-9]|$)",
    re.IGNORECASE,
)
CLOCK_AMPM_SPACE_RE = re.compile(
    r"\b(1[0-2]|0?[1-9])\s+([0-5]\d)\s*(am|pm)\b",
    re.IGNORECASE,
)
LANDMARK_POSITIVE_RE = re.compile(
    r"\b(ODO|TOTAL|TRIP|KM/H|KMPH|MPH|HERO|HONDA|SUZUKI|PLATINA|SPLENDOR|ECONOMY|GEAR|IGNITION|RESET|MODE|PUSH)\b",
    re.IGNORECASE,
)
GARBLE_UPSIDE_DOWN_TOKENS = ("OJEH", "IXZNS", "IHZNS", "OHL", "H06SEO", "WHDUR", "ERO")


def rotate_image_by_code(img: np.ndarray, ori_idx: int) -> np.ndarray:
    """Apply canonical orientation index: 0=original, 1=90cw, 2=90ccw, 3=180."""
    if ori_idx == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if ori_idx == 2:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if ori_idx == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    return img


def map_point_to_original(
    pt: Tuple[float, float], ori_idx: int, orig_w: int, orig_h: int
) -> Tuple[float, float]:
    """Map a point from oriented frame `ori_idx` back to original frame (orig_w, orig_h)."""
    x, y = float(pt[0]), float(pt[1])
    if ori_idx == 1:  # 90 CW -> inverse is 90 CCW: orig_x = y, orig_y = orig_h - 1 - x (wait: 90 CW maps (ox, oy) -> (orig_h-1-oy, ox))
        return y, max(0.0, orig_h - 1.0 - x)
    if ori_idx == 2:  # 90 CCW maps (ox, oy) -> (oy, orig_w-1-ox)
        return max(0.0, orig_w - 1.0 - y), x
    if ori_idx == 3:  # 180
        return max(0.0, orig_w - 1.0 - x), max(0.0, orig_h - 1.0 - y)
    return x, y


def map_box_to_original(
    box: List[List[float]], ori_idx: int, orig_w: int, orig_h: int
) -> List[List[float]]:
    return [list(map_point_to_original((p[0], p[1]), ori_idx, orig_w, orig_h)) for p in box]


def box_bounds(box: List[List[float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def box_iou(box_a: List[List[float]], box_b: List[List[float]], expand_ratio: float = 0.20) -> float:
    ax1, ay1, ax2, ay2 = box_bounds(box_a)
    bx1, by1, bx2, by2 = box_bounds(box_b)
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    ax1 -= aw * expand_ratio
    ax2 += aw * expand_ratio
    ay1 -= ah * expand_ratio
    ay2 += ah * expand_ratio
    bx1 -= bw * expand_ratio
    bx2 += bw * expand_ratio
    by1 -= bh * expand_ratio
    by2 += bh * expand_ratio

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1e-6)


def detect_clocks_in_detections(
    detections: List[Dict[str, Any]],
    frame_shape: Optional[Tuple[int, ...]] = None,
    ori_idx: int = 0,
    orig_shape: Optional[Tuple[int, ...]] = None,
) -> List[Dict[str, Any]]:
    """Extract clock digits & original-space boxes from OCR detections."""
    clocks: List[Dict[str, Any]] = []
    ow, oh = (orig_shape[1], orig_shape[0]) if orig_shape else (0, 0)
    for d in detections:
        txt = (d.get("text") or "").strip()
        m = CLOCK_RE.search(txt) or CLOCK_AMPM_SPACE_RE.search(txt)
        hh, mm = (m.group(1), m.group(2)) if m else (None, None)
        # Check for standalone AM/PM detection with 4 digits e.g. '137AM' -> 1:37
        if not m:
            m2 = re.match(r"^(\d{1,2})(\d{2})\s*(?:AM|PM)$", txt, re.IGNORECASE)
            if m2 and 1 <= int(m2.group(1)) <= 12 and 0 <= int(m2.group(2)) <= 59:
                hh, mm = m2.group(1), m2.group(2)
        if hh is None or mm is None:
            continue
        box = d.get("box") or []
        orig_box = map_box_to_original(box, ori_idx, ow, oh) if (box and orig_shape) else box
        clocks.append({
            "text": txt,
            "digits": f"{int(hh)}{mm}",
            "padded_digits": f"{int(hh):02d}{mm}",
            "box": box,
            "orig_box": orig_box,
            "ori_idx": ori_idx,
        })
    return clocks


def candidate_is_clock_like(
    odo: Dict[str, Any],
    raw_digits: str,
    detections: List[Dict[str, Any]],
    clocks: List[Dict[str, Any]],
    candidate_orig_box: Optional[List[List[float]]] = None,
) -> bool:
    """Return True if candidate matches a detected clock or overlaps a clock box."""
    if not raw_digits:
        return False
    # Exact or prefix match to detected clocks (e.g. 4:22 -> 4222 with adjacent gear '2', or 10:17 -> 1017)
    for clk in clocks:
        cd = clk["digits"]
        pd = clk["padded_digits"]
        if raw_digits in (cd, pd):
            return True
        if len(raw_digits) == 4 and (raw_digits.startswith(cd) or raw_digits.endswith(cd)):
            # Only flag 4-digit extension (e.g., 4:22 + GEAR 2 -> 4222) when no explicit ODO/TOTAL anchor
            has_odo = any(re.search(r"\b(ODO|TOTAL)\b", d.get("text", ""), re.I) for d in detections)
            if not has_odo:
                return True
        if candidate_orig_box and clk.get("orig_box"):
            if box_iou(candidate_orig_box, clk["orig_box"], expand_ratio=0.35) >= 0.25:
                return True

    # Two separate adjacent tokens forming a clock: e.g. '10' and '17' with PM/AM or GEAR nearby
    if len(raw_digits) == 4 and re.fullmatch(r"(0?\d|1\d|2[0-3])[0-5]\d", raw_digits):
        hh, mm = raw_digits[:-2], raw_digits[-2:]
        has_time_cues = any(
            re.search(r"\b(AM|PM)\b", d.get("text", ""), re.I)
            or re.fullmatch(r"GEAR", d.get("text", "").strip(), re.I)
            for d in detections
        )
        has_split_tokens = any(d.get("text", "").strip() == hh for d in detections) and any(
            mm in d.get("text", "") for d in detections
        )
        if has_time_cues and has_split_tokens:
            return True

    return False


def orientation_landmark_score(detections: List[Dict[str, Any]], img_h: int) -> float:
    """Score how likely this orientation is upright based on readable text and tick layout."""
    score = 0.0
    for d in detections:
        txt = (d.get("text") or "").strip()
        upper = txt.upper()
        conf = float(d.get("confidence") or 0.0)
        if conf < 0.55:
            continue
        if LANDMARK_POSITIVE_RE.search(txt):
            score += 2.0 * conf
        if CLOCK_RE.search(txt) or CLOCK_AMPM_SPACE_RE.search(txt):
            score += 1.5 * conf
        if any(g in upper for g in GARBLE_UPSIDE_DOWN_TOKENS):
            score -= 2.5
        if d.get("box"):
            x1, y1, x2, y2 = box_bounds(d["box"])
            bw, bh = x2 - x1, y2 - y1
            if txt.isdigit() and len(txt) >= 5 and bw > bh * 1.4:
                score += 1.0 * conf
            if txt in ("100", "110", "120", "140") and bw > bh:
                score += 0.35
            if "KM/H" in upper and y1 > img_h * 0.40:
                score += 1.0
    return score


def best_upright_orientation_scores(
    oriented_frames: Dict[int, np.ndarray],
    run_ocr_fn: Any,
    cached_detections: Optional[Dict[int, List[Dict[str, Any]]]] = None,
) -> Tuple[Dict[int, List[Dict[str, Any]]], List[int]]:
    """Run OCR (if not cached) on the 4 orientations and rank by upright dashboard landmarks."""
    dets = dict(cached_detections or {})
    scores: Dict[int, float] = {}
    for ori in (0, 1, 2, 3):
        frame = oriented_frames[ori]
        if ori not in dets:
            dets[ori] = run_ocr_fn(frame)
        scores[ori] = orientation_landmark_score(dets[ori], frame.shape[0])
    ranked = sorted((0, 1, 2, 3), key=lambda o: scores[o], reverse=True)
    return dets, ranked
