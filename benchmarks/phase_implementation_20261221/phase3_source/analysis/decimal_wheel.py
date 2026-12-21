"""Visual decimal-wheel detector for mechanical odometer drums.

Evaluates the final digit wheel against the preceding wheels using multiple
complementary visual cues:
  - Shared-threshold background polarity & bright-fraction shift
  - Background & percentile luminance shifts (p25, p50, p75) normalized by dynamic range
  - Chromatic difference in LAB (a*, b*) when colour is present (grayscale-safe fallback)
  - Inter-wheel step ratio & digit height/alignment geometry
  - Explicit tenths/decimal markings near the final wheel
  - Crop quality, blur, and glare washout guards
"""
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _order_quad_points(box: List[List[float]]) -> np.ndarray:
    pts = np.asarray(box, dtype=np.float32)
    if pts.shape != (4, 2):
        xs = pts[:, 0]
        ys = pts[:, 1]
        return np.array(
            [
                [xs.min(), ys.min()],
                [xs.max(), ys.min()],
                [xs.max(), ys.max()],
                [xs.min(), ys.max()],
            ],
            dtype=np.float32,
        )
    # Preserve reading-order orientation [tl, tr, br, bl] when p0->p1 already spans the long drum axis
    # (critical for 90-deg and 180-deg rotated displays where wheel 5 is not at image-right).
    w_top = float(np.linalg.norm(pts[1] - pts[0]))
    h_left = float(np.linalg.norm(pts[3] - pts[0]))
    if w_top >= h_left * 1.15:
        return pts
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _extract_wheel_core(
    image: np.ndarray,
    box: List[List[float]],
    start_frac: float = 0.0,
) -> Optional[Tuple[np.ndarray, int, int]]:
    if image is None or image.size == 0 or not box:
        return None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    pts = _order_quad_points(box)
    if start_frac > 0.0:
        pts[0] = pts[0] + (pts[1] - pts[0]) * start_frac
        pts[3] = pts[3] + (pts[2] - pts[3]) * start_frac

    raw_w = max(float(np.linalg.norm(pts[1] - pts[0])), float(np.linalg.norm(pts[2] - pts[3])))
    raw_h = max(float(np.linalg.norm(pts[3] - pts[0])), float(np.linalg.norm(pts[2] - pts[1])))
    if raw_w < 24.0 or raw_h < 8.0:
        return None

    w = max(120, min(600, int(round(raw_w))))
    h = max(28, min(140, int(round(raw_h))))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(pts, dst)
    warp = cv2.warpPerspective(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Trim outer dark/flat bezel margins (up to 12% on left/right).
    g_mid = cv2.cvtColor(warp[int(h * 0.20) : max(int(h * 0.80), int(h * 0.20) + 2), :], cv2.COLOR_BGR2GRAY)
    col_rng = g_mid.max(axis=0).astype(np.float32) - g_mid.min(axis=0).astype(np.float32)
    thr = max(12.0, float(np.percentile(col_rng, 75)) * 0.25)
    left, right = 0, w - 1
    max_trim = int(w * 0.12)
    while left < max_trim and col_rng[left] < thr:
        left += 1
    while right > w - 1 - max_trim and col_rng[right] < thr:
        right -= 1
    if right - left < w * 0.65:
        left, right = 0, w - 1

    y1 = int(h * 0.22)
    y2 = max(y1 + 4, int(h * 0.78))
    core = warp[y1:y2, left : right + 1]
    if core.shape[0] < 6 or core.shape[1] < 36:
        return None
    return core, int(round(raw_w)), int(round(raw_h))


def _cell_stats(cell_gray: np.ndarray, cell_lab: np.ndarray, ref_thresh: float) -> Dict[str, Any]:
    ch, _ = cell_gray.shape[:2]
    hi_mask = cell_gray >= ref_thresh
    lo_mask = ~hi_mask
    hi_frac = float(hi_mask.mean())

    p15, p25, p50, p75, p85 = np.percentile(cell_gray, [15, 25, 50, 75, 85])
    # Dominant cluster under the shared reference threshold approximates background.
    dom_mask = hi_mask if hi_frac >= 0.52 else lo_mask
    ink_mask = ~dom_mask
    bg_l = float(cell_gray[dom_mask].mean()) if dom_mask.any() else float(p50)
    fg_l = float(cell_gray[ink_mask].mean()) if ink_mask.any() else float(p50)
    bg_ab = cell_lab[dom_mask][:, 1:].mean(axis=0) - 128.0 if dom_mask.any() else cell_lab[:, :, 1:].mean(axis=(0, 1)) - 128.0

    ys_ink = np.where(ink_mask.any(axis=1))[0]
    ink_h_frac = float((ys_ink[-1] - ys_ink[0] + 1) / max(ch, 1)) if len(ys_ink) else 0.0
    ink_cy_frac = float((ys_ink.mean() + 0.5) / max(ch, 1)) if len(ys_ink) else 0.5

    return {
        "hi_frac": hi_frac,
        "bg_bright": hi_frac >= 0.55,
        "bg_l": bg_l,
        "fg_l": fg_l,
        "contrast": float(p85 - p15),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "glare_frac": float((cell_gray >= 248).mean()),
        "bg_ab": bg_ab,
        "ink_h_frac": ink_h_frac,
        "ink_cy_frac": ink_cy_frac,
    }


def _check_explicit_tenths_cue(
    box: List[List[float]],
    detections: Optional[List[Dict[str, Any]]],
) -> bool:
    if not detections:
        return False
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    bx1, bx2 = min(xs), max(xs)
    by1, by2 = min(ys), max(ys)
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    last_x = bx1 + bw * 0.78

    for d in detections:
        txt = d["text"].strip().lower()
        if txt in (".", ",", "1/10", "0.1"):
            dxs = [p[0] for p in d["box"]]
            dys = [p[1] for p in d["box"]]
            dcx = sum(dxs) / len(dxs)
            dcy = sum(dys) / len(dys)
            if last_x - bw * 0.15 <= dcx <= bx2 + bw * 0.25 and by1 - bh * 0.5 <= dcy <= by2 + bh * 0.8:
                return True
    return False


def analyze_decimal_wheel(
    image: Optional[np.ndarray],
    box: Optional[List[List[float]]],
    num_digits: int = 6,
    start_frac: float = 0.0,
    detections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Classify whether the final wheel of an N-digit mechanical drum is a tenths wheel.

    Returns dict with keys:
      - status: 'decimal' | 'whole' | 'ambiguous'
      - hasDecimalWheel: bool
      - decimalConfidence: float (0.0..0.99)
      - decimalScore: float
      - features: diagnostic dict
      - reason: str
    """
    if image is None or box is None or num_digits < 4:
        return {
            "status": "ambiguous",
            "hasDecimalWheel": False,
            "decimalConfidence": 0.45,
            "decimalScore": 0.0,
            "features": {},
            "reason": "no_visual_image_for_wheel_verification",
        }

    extracted = _extract_wheel_core(image, box, start_frac=start_frac)
    if extracted is None:
        return {
            "status": "ambiguous",
            "hasDecimalWheel": False,
            "decimalConfidence": 0.45,
            "decimalScore": 0.0,
            "features": {},
            "reason": "wheel_crop_too_small",
        }

    core, raw_w, raw_h = extracted
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB).astype(np.float32)

    dyn_range = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_frac = float((gray >= 248).mean())
    chroma = float(np.linalg.norm(lab[:, :, 1:] - 128.0, axis=2).mean())
    is_grayscale = chroma < 3.5

    if dyn_range < 20.0 or glare_frac >= 0.45 or lap_var < 12.0:
        return {
            "status": "ambiguous",
            "hasDecimalWheel": False,
            "decimalConfidence": 0.48,
            "decimalScore": 0.0,
            "features": {
                "dynamicRange": round(dyn_range, 1),
                "laplacianVar": round(lap_var, 1),
                "glareFrac": round(glare_frac, 3),
                "isGrayscale": is_grayscale,
            },
            "reason": "degraded_wheel_image_quality",
        }

    cw = core.shape[1]
    ref_end = max(1, int(cw * (num_digits - 1) / num_digits))
    ref_thresh, _ = cv2.threshold(gray[:, :ref_end], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cells: List[Dict[str, Any]] = []
    for i in range(num_digits):
        x1 = int(round(i * cw / num_digits))
        x2 = int(round((i + 1) * cw / num_digits))
        pad = max(1, int((x2 - x1) * 0.12))
        cx1 = min(x2 - 2, x1 + pad)
        cx2 = max(cx1 + 2, x2 - pad)
        cells.append(_cell_stats(gray[:, cx1:cx2], lab[:, cx1:cx2], ref_thresh=float(ref_thresh)))

    ref = cells[:-1]
    last = cells[-1]

    med_hi = float(np.median([c["hi_frac"] for c in ref]))
    med_bg = float(np.median([c["bg_l"] for c in ref]))
    med_p25 = float(np.median([c["p25"] for c in ref]))
    med_p50 = float(np.median([c["p50"] for c in ref]))
    med_p75 = float(np.median([c["p75"] for c in ref]))
    med_ab = np.median([c["bg_ab"] for c in ref], axis=0)
    med_ink_h = float(np.median([c["ink_h_frac"] for c in ref]))
    med_ink_cy = float(np.median([c["ink_cy_frac"] for c in ref]))

    hi_jump = last["hi_frac"] - med_hi
    bg_jump = last["bg_l"] - med_bg
    p25_jump = last["p25"] - med_p25
    p50_jump = last["p50"] - med_p50
    p75_jump = last["p75"] - med_p75
    ab_dist = float(np.linalg.norm(last["bg_ab"] - med_ab))

    ref_bright_majority = med_hi >= 0.62
    last_bright_majority = last["hi_frac"] >= 0.60 or (
        last["hi_frac"] >= 0.48 and bg_jump >= 80.0 and p50_jump >= 60.0
    )
    polarity_flipped = (
        (
            not ref_bright_majority
            and last_bright_majority
            and hi_jump >= 0.17
            and (p25_jump >= 35.0 or bg_jump >= 24.0 or (p50_jump >= 24.0 and p75_jump >= 24.0))
        )
        or (ref_bright_majority and last["hi_frac"] <= 0.42 and hi_jump <= -0.22 and bg_jump <= -24.0)
    )

    ref_steps = [abs(ref[i + 1]["p50"] - ref[i]["p50"]) for i in range(len(ref) - 1)]
    last_step = abs(last["p50"] - ref[-1]["p50"])
    med_step = float(np.median(ref_steps)) if ref_steps else 10.0
    step_ratio = last_step / max(10.0, med_step)

    # Guard against specular glare washout masquerading as a bright decimal wheel.
    if last["glare_frac"] > 0.35 and last["contrast"] < 28.0:
        return {
            "status": "ambiguous",
            "hasDecimalWheel": False,
            "decimalConfidence": 0.50,
            "decimalScore": 0.0,
            "features": {
                "lastGlareFrac": round(last["glare_frac"], 3),
                "lastContrast": round(last["contrast"], 1),
                "isGrayscale": is_grayscale,
            },
            "reason": "glare_occlusion_on_final_wheel",
        }

    norm_scale = max(45.0, dyn_range)
    p25_norm = abs(p25_jump) / norm_scale
    p75_norm = abs(p75_jump) / norm_scale

    # Combine multi-feature evidence into a normalized score in [0, 1].
    score = 0.0
    if polarity_flipped:
        score += 0.36
    if abs(hi_jump) >= 0.15:
        score += min(0.28, (abs(hi_jump) - 0.10) * 0.75)
    if (p25_norm >= 0.18 and p75_norm >= 0.18) or (
        (p25_norm >= 0.18 or p75_norm >= 0.18) and abs(p50_jump) >= 18.0
    ):
        score += min(0.24, max(p25_norm, p75_norm) * 0.55)
    if abs(bg_jump) >= 24.0:
        score += min(0.20, abs(bg_jump) / 140.0)
    if not is_grayscale and ab_dist >= 7.5:
        score += min(0.16, (ab_dist - 5.0) / 45.0)
    if step_ratio >= 1.8 and last_step >= 20.0:
        score += 0.08
    if abs(last["ink_h_frac"] - med_ink_h) >= 0.22 or abs(last["ink_cy_frac"] - med_ink_cy) >= 0.14:
        score += 0.06
    explicit_cue = _check_explicit_tenths_cue(box, detections)
    if explicit_cue:
        score += 0.18

    # Require combined evidence rather than mild uneven lighting or a single weak cue.
    structural_luma_support = (
        polarity_flipped
        or (
            abs(hi_jump) >= 0.22
            and (
                abs(bg_jump) >= 24.0
                or abs(p50_jump) >= 24.0
                or (p25_norm >= 0.25 and p75_norm >= 0.18)
            )
        )
        or (abs(bg_jump) >= 35.0 and abs(p50_jump) >= 25.0)
    )
    has_sufficient_contrast = last["contrast"] >= 18.0

    features = {
        "refHiFrac": round(med_hi, 3),
        "lastHiFrac": round(last["hi_frac"], 3),
        "hiJump": round(hi_jump, 3),
        "polarityFlipped": polarity_flipped,
        "bgJump": round(bg_jump, 1),
        "p25Jump": round(p25_jump, 1),
        "p50Jump": round(p50_jump, 1),
        "p75Jump": round(p75_jump, 1),
        "chromaDiffAB": round(ab_dist, 1),
        "stepRatio": round(step_ratio, 2),
        "dynamicRange": round(dyn_range, 1),
        "laplacianVar": round(lap_var, 1),
        "isGrayscale": is_grayscale,
        "explicitCue": explicit_cue,
        "rawSize": [raw_w, raw_h],
    }

    if score >= 0.45 and structural_luma_support and has_sufficient_contrast:
        conf = round(min(0.97, 0.84 + 0.25 * (score - 0.45)), 3)
        return {
            "status": "decimal",
            "hasDecimalWheel": True,
            "decimalConfidence": conf,
            "decimalScore": round(score, 3),
            "features": features,
            "reason": "visual_decimal_wheel_detected",
        }

    if score <= 0.22 and not polarity_flipped and abs(hi_jump) < 0.14 and abs(bg_jump) <= 18.0 and abs(p50_jump) <= 18.0:
        conf = round(min(0.96, 0.87 + 0.40 * (0.22 - score)), 3)
        return {
            "status": "whole",
            "hasDecimalWheel": False,
            "decimalConfidence": conf,
            "decimalScore": round(score, 3),
            "features": features,
            "reason": "uniform_whole_km_wheels",
        }

    return {
        "status": "ambiguous",
        "hasDecimalWheel": False,
        "decimalConfidence": round(max(0.40, min(0.64, 0.64 - abs(score - 0.34))), 3),
        "decimalScore": round(score, 3),
        "features": features,
        "reason": "uncertain_final_wheel_differentiation",
    }
