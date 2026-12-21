"""Independent dashboard display and odometer window localization."""

import math
import re
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .context_filter import CLOCK_RE, CLOCK_AMPM_SPACE_RE, box_bounds

TICK_TEXTS = {"0", "10", "20", "30", "40", "50", "60", "70", "80", "90", "100", "110", "120", "130", "140", "160", "180", "200"}


def _clip_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Tuple[int, int, int, int]:
    return (
        max(0, min(w - 2, int(round(x1)))),
        max(0, min(h - 2, int(round(y1)))),
        max(2, min(w, int(round(x2)))),
        max(2, min(h, int(round(y2)))),
    )


def _dedup_rois(rois: List[Dict[str, Any]], max_count: int = 5) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for item in sorted(rois, key=lambda r: r.get("score", 0.0), reverse=True):
        x1, y1, x2, y2 = item["bounds"]
        if x2 - x1 < 24 or y2 - y1 < 12:
            continue
        overlap_dup = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["bounds"]
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area = min((x2 - x1) * (y2 - y1), (kx2 - kx1) * (ky2 - ky1))
                if inter / max(area, 1) > 0.65:
                    overlap_dup = True
                    break
        if not overlap_dup:
            kept.append(item)
            if len(kept) >= max_count:
                break
    return kept


def propose_landmark_rois(
    frame: np.ndarray, detections: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Use detected text landmarks (SUZUKI, ODO, TOTAL, TRIP, clocks, speed ticks) to find displays."""
    h, w = frame.shape[:2]
    rois: List[Dict[str, Any]] = []

    tick_centers = []
    kmh_box = None
    for d in detections:
        txt = (d.get("text") or "").strip()
        upper = txt.upper()
        box = d.get("box") or []
        if not box:
            continue
        x1, y1, x2, y2 = box_bounds(box)
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        if "SUZUKI" in upper or "SUZKI" in upper:
            rois.append({
                "bounds": _clip_box(cx - 1.15 * bw, y2 + 0.4 * bh, cx + 1.15 * bw, y2 + 4.4 * bh, w, h),
                "kind": "lcd",
                "source": "suzuki_below",
                "score": 3.0,
            })
        if any(k in upper for k in ("ODO", "TOTAL")):
            rois.append({
                "bounds": _clip_box(x1 - 0.8 * bw, y1 - 1.2 * bh, x2 + 4.5 * bw, y2 + 2.2 * bh, w, h),
                "kind": "lcd",
                "source": "odo_anchor",
                "score": 3.5,
            })
        if "TRIP" in upper or (re.search(r"^\d+\.\d$", txt) and float(txt) < 2000):
            # Hero Splendor/Glamour style: TOTAL ODO sits below TRIP
            rois.append({
                "bounds": _clip_box(x1 - 1.5 * bw, y1 - 0.5 * bh, x2 + 1.8 * bw, y2 + 6.5 * bh, w, h),
                "kind": "lcd",
                "source": "trip_below",
                "score": 2.4,
            })
        if CLOCK_RE.search(txt) or CLOCK_AMPM_SPACE_RE.search(txt) or re.match(r"^\d{3,4}(AM|PM)$", upper):
            rois.append({
                "bounds": _clip_box(cx - 2.6 * bw, y1 - 3.2 * bh, cx + 2.6 * bw, y2 + 3.2 * bh, w, h),
                "kind": "lcd",
                "source": "clock_vicinity",
                "score": 2.6,
            })
        if "KM/H" in upper or "KMPH" in upper:
            kmh_box = (x1, y1, x2, y2, bw, bh, cx, cy)
        if txt in TICK_TEXTS and float(d.get("confidence") or 0.0) >= 0.80:
            tick_centers.append((cx, cy, bw, bh))

    if len(tick_centers) >= 2:
        xs = [c[0] for c in tick_centers]
        ys = [c[1] for c in tick_centers]
        avg_bh = float(np.median([c[3] for c in tick_centers]))
        x1, x2 = min(xs) - 1.2 * avg_bh, max(xs) + 1.2 * avg_bh
        # Drum usually sits inside the middle third of the speedo arc
        y_top = min(ys) + 0.12 * (max(ys) - min(ys))
        y_bot = min(h, max(ys) + 1.5 * avg_bh)
        if kmh_box is not None:
            y_bot = min(y_bot, kmh_box[1] + 0.3 * kmh_box[5])
        if y_bot > y_top + 20:
            rois.append({
                "bounds": _clip_box(x1, y_top, x2, y_bot, w, h),
                "kind": "dial_interior",
                "source": "speedo_ticks_hull",
                "score": 2.3,
            })

    return _dedup_rois(rois, max_count=4)


def propose_visual_enclosures(frame: np.ndarray) -> List[Dict[str, Any]]:
    """Locate colored backlit LCDs and monochrome screen enclosures without OCR seeds."""
    h, w = frame.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(frame, (max(32, int(w * scale)), max(32, int(h * scale)))) if scale < 1.0 else frame
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    rois: List[Dict[str, Any]] = []

    # 1. Backlit orange / amber / green / blue LCD regions
    orange_mask = cv2.inRange(hsv, (0, 90, 80), (30, 255, 255)) | cv2.inRange(hsv, (165, 90, 80), (180, 255, 255))
    olive_mask = cv2.inRange(hsv, (25, 24, 55), (95, 220, 245))
    for name, mask in (("backlit_warm", orange_mask), ("backlit_olive", olive_mask)):
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, cw, ch = cv2.boundingRect(c)
            area = cw * ch
            if area < 0.004 * sw * sh or area > 0.30 * sw * sh:
                continue
            ratio = cw / max(ch, 1)
            if not (1.2 <= ratio <= 7.5 or 1.2 <= 1.0 / max(ratio, 1e-4) <= 7.5):
                continue
            # Ignore bottom keychain / tank region for loose LCD matches
            if (y + ch * 0.5) / sh > 0.80:
                continue
            pad_x, pad_y = int(0.08 * cw), int(0.12 * ch)
            rois.append({
                "bounds": _clip_box((x - pad_x) / scale, (y - pad_y) / scale, (x + cw + pad_x) / scale, (y + ch + pad_y) / scale, w, h),
                "kind": "lcd",
                "source": name,
                "score": 2.8 if name == "backlit_warm" else 2.0,
            })

    # 2. Central structural screen / bezel enclosures via local edge rectangles
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    _, bw_img = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    conn = cv2.morphologyEx(bw_img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)))
    cnts, _ = cv2.findContours(conn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < 0.006 * sw * sh or area > 0.25 * sw * sh:
            continue
        ratio = cw / max(ch, 1)
        if not (1.8 <= ratio <= 7.5):
            continue
        cx_n, cy_n = (x + cw / 2.0) / sw, (y + ch / 2.0) / sh
        if not (0.15 <= cx_n <= 0.85 and 0.12 <= cy_n <= 0.78):
            continue
        rois.append({
            "bounds": _clip_box((x - 4) / scale, (y - 4) / scale, (x + cw + 4) / scale, (y + ch + 4) / scale, w, h),
            "kind": "enclosure",
            "source": "edge_rect",
            "score": 1.4 + min(1.0, area / (0.05 * sw * sh)),
        })

    return _dedup_rois(rois, max_count=4)
