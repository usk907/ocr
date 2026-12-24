"""Lightweight, decimal- and leading-digit-safe numeric recognizer for odometer crops.

Uses only OpenCV, NumPy, and the caller's existing OCR callable (zero PyTorch,
zero extra model weights — safe for 1 GB RAM / 2 vCPU EC2 environments).

Never fabricates missing digits or guesses decimal placement without visual evidence
from analysis.decimal_wheel.analyze_decimal_wheel.
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .decimal_wheel import analyze_decimal_wheel

_PHONE_10_RE = re.compile(r"^[6-9]\d{9}$")
_STRICT_NUM_RE = re.compile(
    r"^\s*(?:ODO(?:METER)?|TOTAL)?\s*[:=]?\s*(\d{1,3}(?:,\d{3})+|\d{1,7})(?:\.(\d{1,2}))?\s*(km|mi|miles|k|m)?\s*$",
    re.I,
)
_DIGIT_RUN_RE = re.compile(r"(?<!\d)\d+(?!\d)")


def clean_numeric_token(text: str, *, allow_truncated_unit: bool = True) -> Optional[Dict[str, Any]]:
    """Parse a raw OCR string into a leading-zero-preserving numeric token dict, or None.

    Rejects timestamps, ratios, phone numbers, >7 integer digits, and stray non-unit letters.
    When `allow_truncated_unit=True`, accepts a trailing single 'k' or 'm' on 4-7 digit
    readings (e.g. '11773k', '77062m') while marking unit=None and unitTruncated=True.
    """
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    if not s or re.search(r"[:/\-]|km\s*/\s*h|kmph|mph|rpm|trip|gear|range|temp|volt|°|%", s, re.I):
        return None
    runs = _DIGIT_RUN_RE.findall(s.replace(",", ""))
    if any(_PHONE_10_RE.fullmatch(tok) or len(tok) > 7 for tok in runs):
        return None
    m = _STRICT_NUM_RE.fullmatch(s)
    if not m:
        return None
    int_part = m.group(1).replace(",", "")
    frac_part = m.group(2)
    raw_unit = (m.group(3) or "").lower()
    if len(int_part) > 7:
        return None
    if raw_unit in ("k", "m"):
        if not allow_truncated_unit or len(int_part) < 4:
            return None
        unit = None
        unit_truncated = True
    elif raw_unit == "km":
        unit = "km"
        unit_truncated = False
    elif raw_unit in ("mi", "miles"):
        unit = "mi"
        unit_truncated = False
    else:
        unit = None
        unit_truncated = False
    digits = f"{int_part}.{frac_part}" if frac_part is not None else int_part
    val_f = float(digits)
    value = int(val_f) if val_f.is_integer() and frac_part is None else val_f
    return {
        "digits": digits,
        "intDigits": int_part,
        "hasExplicitDecimal": frac_part is not None,
        "value": value,
        "unit": unit,
        "unitTruncated": unit_truncated,
    }


def _order_quad_long_axis(box: Sequence[Sequence[float]]) -> np.ndarray:
    """Order quad points preserving [tl, tr, br, bl] along the reading axis."""
    pts = np.asarray(box, dtype=np.float32)
    if pts.shape != (4, 2):
        xs, ys = pts[:, 0], pts[:, 1]
        return np.array(
            [[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]],
            dtype=np.float32,
        )
    return pts


def expand_display_box(
    box: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    *,
    pad_left_h: float = 0.65,
    pad_right_h: float = 0.75,
    pad_y_h: float = 0.35,
) -> Optional[np.ndarray]:
    """Expand an oriented OCR quad along its reading vector using box height as digit-width proxy.

    Returns 4x2 float32 quad clipped safely to image boundaries.
    """
    pts = _order_quad_long_axis(box)
    top_vec = pts[1] - pts[0]
    left_vec = pts[3] - pts[0]
    bw = float(np.linalg.norm(top_vec))
    bh = float(np.linalg.norm(left_vec))
    if bw < 6.0 or bh < 4.0:
        return None
    u_x = top_vec / bw
    u_y = left_vec / bh
    p0 = pts[0] - u_x * (bh * pad_left_h) - u_y * (bh * pad_y_h)
    p1 = pts[1] + u_x * (bh * pad_right_h) - u_y * (bh * pad_y_h)
    p2 = pts[2] + u_x * (bh * pad_right_h) + u_y * (bh * pad_y_h)
    p3 = pts[3] - u_x * (bh * pad_left_h) + u_y * (bh * pad_y_h)
    quad = np.array([p0, p1, p2, p3], dtype=np.float32)
    quad[:, 0] = np.clip(quad[:, 0], 0.0, float(max(1, img_w - 1)))
    quad[:, 1] = np.clip(quad[:, 1], 0.0, float(max(1, img_h - 1)))
    return quad


def _warp_quad(image: np.ndarray, quad: np.ndarray, max_dim: int = 960) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Warp quad into an upright horizontal strip; return (strip, inv_homography)."""
    w = max(float(np.linalg.norm(quad[1] - quad[0])), float(np.linalg.norm(quad[2] - quad[3])))
    h = max(float(np.linalg.norm(quad[3] - quad[0])), float(np.linalg.norm(quad[2] - quad[1])))
    if w < 12.0 or h < 8.0:
        return None, None
    scale = min(3.0, max_dim / max(w, h))
    # Ensure comfortable OCR digit height (~64px) without bloating memory.
    if h * scale < 56.0:
        scale = min(4.0, 64.0 / h)
    dw = max(16, min(max_dim, int(round(w * scale))))
    dh = max(16, min(320, int(round(h * scale))))
    dst = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(quad, dst)
    inv = cv2.getPerspectiveTransform(dst, quad)
    strip = cv2.warpPerspective(image, mat, (dw, dh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return strip, inv


def _build_variants(crop: np.ndarray, max_variants: int = 3) -> List[Tuple[str, np.ndarray]]:
    """Build bounded local enhancement variants preserving decimal dot and thin strokes."""
    variants: List[Tuple[str, np.ndarray]] = [("raw", crop)]
    if max_variants <= 1:
        return variants
    # 1. Mild LAB-CLAHE + unsharp mask (lifts faint leading '1' and low-contrast LCD segments).
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 4))
    l_eq = clahe.apply(l_ch)
    eq_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    sharp = cv2.addWeighted(eq_bgr, 1.45, cv2.GaussianBlur(eq_bgr, (0, 0), 1.4), -0.45, 0)
    variants.append(("clahe_sharp", sharp))
    if max_variants <= 2:
        return variants
    # 2. Bilateral-denoised grayscale stretched to full range (suppresses hairline scratches like od63).
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    den = cv2.bilateralFilter(gray, 5, 35, 35)
    p2, p98 = np.percentile(den, [2, 98])
    if p98 - p2 >= 12:
        stretched = np.clip((den.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
    else:
        stretched = den
    variants.append(("denoise_stretch", cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)))
    return variants[:max_variants]


def _box_touches_edge(box: Sequence[Sequence[float]], w: int, h: int, margin_frac: float = 0.025) -> Tuple[bool, bool]:
    xs = [float(p[0]) for p in box]
    left = min(xs) <= max(2.0, w * margin_frac)
    right = max(xs) >= min(w - 2.0, w * (1.0 - margin_frac))
    return left, right


def recognize_display_crop(
    crop: np.ndarray,
    run_ocr_fn: Callable[[np.ndarray], List[Dict[str, Any]]],
    *,
    num_variants: int = 3,
    is_mechanical: bool = False,
    check_decimal_wheel: bool = True,
) -> Dict[str, Any]:
    """Recognize numeric candidates from a display crop with clipping & decimal checks."""
    if crop is None or crop.size == 0:
        return {"candidates": [], "best": None, "uncertain": True, "reasons": ["empty_crop"]}
    ch, cw = crop.shape[:2]
    distinct_evidence = os.getenv('OCR_NUMERIC_DISTINCT_EVIDENCE') == '1'
    all_cands: List[Dict[str, Any]] = []
    grouped: Dict[str, Dict[str, Any]] = {}
    seen_frames = []

    for vname, frame in _build_variants(crop, max_variants=max(1, min(num_variants, 3))):
        if distinct_evidence:
            if any(np.array_equal(frame, previous) for previous in seen_frames):
                continue
            seen_frames.append(frame)
        dets = run_ocr_fn(frame) or []
        for d in dets:
            parsed = clean_numeric_token(str(d.get("text", "")), allow_truncated_unit=True)
            if not parsed or len(parsed["intDigits"]) < 3:
                continue
            conf = float(d.get("confidence") or 0.0)
            box = d.get("box") or [[0, 0], [cw, 0], [cw, ch], [0, ch]]
            c_left, c_right = _box_touches_edge(box, cw, ch)
            digits = parsed["digits"]
            dec_status = None
            dec_conf = None
            val = parsed["value"]
            if (
                check_decimal_wheel
                and is_mechanical
                and not parsed["hasExplicitDecimal"]
                and len(parsed["intDigits"]) == 6
            ):
                dw = analyze_decimal_wheel(crop, box, num_digits=6, detections=dets)
                dec_status = dw["status"]
                dec_conf = dw["decimalConfidence"]
                if dw["status"] == "decimal":
                    digits = f"{parsed['intDigits'][:-1]}.{parsed['intDigits'][-1]}"
                    val = round(float(parsed["intDigits"]) / 10.0, 1)
            entry = {
                "digits": digits,
                "rawDigits": parsed["digits"],
                "value": val,
                "unit": parsed["unit"],
                "unitTruncated": parsed["unitTruncated"],
                "ocrConfidence": round(conf, 4),
                "decimalStatus": dec_status,
                "decimalPlacementConfidence": dec_conf,
                "clippedLeft": c_left,
                "clippedRight": c_right,
                "box": box,
                "variant": vname,
                "sourceText": d.get("text", ""),
            }
            all_cands.append(entry)
            g = grouped.get(digits)
            if g is None:
                grouped[digits] = {**entry, "supportCount": 1, "variants": [vname]}
            else:
                if not distinct_evidence or vname not in g["variants"]:
                    g["supportCount"] += 1
                if vname not in g["variants"]:
                    g["variants"].append(vname)
                if distinct_evidence:
                    g["clippedLeft"] = g["clippedLeft"] or c_left
                    g["clippedRight"] = g["clippedRight"] or c_right
                if conf > g["ocrConfidence"]:
                    g["ocrConfidence"] = round(conf, 4)
                    g["box"] = box
                    g["clippedLeft"] = g["clippedLeft"] or c_left
                    g["clippedRight"] = g["clippedRight"] or c_right
                if dec_conf is not None and (g["decimalPlacementConfidence"] is None or dec_conf > g["decimalPlacementConfidence"]):
                    g["decimalStatus"] = dec_status
                    g["decimalPlacementConfidence"] = dec_conf

    if not grouped:
        return {"candidates": [], "best": None, "uncertain": True, "reasons": ["no_numeric_candidate"]}

    ranked = sorted(
        grouped.values(),
        key=lambda c: (
            c["decimalStatus"] != "ambiguous",
            c["ocrConfidence"] >= 0.85,
            min(c["supportCount"], 3),
            0 if distinct_evidence else len(c["rawDigits"].replace(".", "")),
            c["ocrConfidence"],
        ),
        reverse=True,
    )
    best = ranked[0]
    reasons: List[str] = []
    if best["clippedLeft"]:
        reasons.append("clipped_left_edge")
    if best["clippedRight"]:
        reasons.append("clipped_right_edge")
    if best["decimalStatus"] == "ambiguous":
        reasons.append("ambiguous_decimal_wheel")
    if best["ocrConfidence"] < 0.90:
        reasons.append("low_ocr_confidence")
    if distinct_evidence and best["supportCount"] < 2:
        reasons.append("insufficient_distinct_passes")
    # Flag conflicting longer/different candidate with decent OCR support.
    for other in ranked[1:]:
        disagreement = other["digits"] != best["digits"] if distinct_evidence else other["rawDigits"] != best["rawDigits"]
        if disagreement and other["ocrConfidence"] >= 0.85:
            reasons.append("conflicting_candidate")
            break
    if best["unitTruncated"]:
        reasons.append("truncated_unit_suffix")
    return {
        "candidates": ranked,
        "best": best,
        "uncertain": bool(reasons),
        "reasons": reasons,
        "rawReads": all_cands,
    }


def recognize_padded_from_box(
    image: np.ndarray,
    box: Sequence[Sequence[float]],
    run_ocr_fn: Callable[[np.ndarray], List[Dict[str, Any]]],
    *,
    is_mechanical: bool = False,
    num_variants: int = 3,
    pad_left_h: float = 0.85,
    pad_right_h: float = 0.95,
    pad_y_h: float = 0.35,
) -> Dict[str, Any]:
    """Warp a padded horizontal strip around `box` and run numeric recovery.

    Maps returned candidate boxes back to original `image` coordinates.
    """
    h, w = image.shape[:2]
    quad = expand_display_box(box, w, h, pad_left_h=pad_left_h, pad_right_h=pad_right_h, pad_y_h=pad_y_h)
    if quad is None:
        return {"candidates": [], "best": None, "uncertain": True, "reasons": ["invalid_box"]}
    strip, inv = _warp_quad(image, quad)
    if strip is None or inv is None:
        return {"candidates": [], "best": None, "uncertain": True, "reasons": ["warp_failed"]}
    res = recognize_display_crop(
        strip, run_ocr_fn, num_variants=num_variants, is_mechanical=is_mechanical, check_decimal_wheel=True
    )
    # Map boxes back to original image coordinate space.
    for c in res.get("candidates", []):
        pts = np.asarray(c["box"], dtype=np.float32).reshape(-1, 1, 2)
        orig = cv2.perspectiveTransform(pts, inv).reshape(-1, 2)
        orig[:, 0] = np.clip(orig[:, 0], 0.0, float(w))
        orig[:, 1] = np.clip(orig[:, 1], 0.0, float(h))
        c["originalBox"] = [[round(float(x), 2), round(float(y), 2)] for x, y in orig]
    return res
