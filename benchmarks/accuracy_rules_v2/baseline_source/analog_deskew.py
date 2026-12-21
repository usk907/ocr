import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


def rotate_bound(img: np.ndarray, angle_deg: float, return_transform: bool = False):
    """Rotates an image by angle_deg (positive = counter-clockwise) without clipping edges."""
    if abs(angle_deg) < 0.5:
        if return_transform:
            return img, np.array([[1., 0., 0.], [0., 1., 0.]], dtype=np.float64)
        return img
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    mat[0, 2] += (new_w / 2.0) - cx
    mat[1, 2] += (new_h / 2.0) - cy
    rotated = cv2.warpAffine(
        img,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return (rotated, mat.copy()) if return_transform else rotated


def estimate_drum_tilt_angle(dial_crop: np.ndarray) -> Optional[float]:
    """
    Estimates the tilt angle (in degrees, [-40, 40]) of the rectangular mechanical
    odometer window inside an analog speedometer crop.
    """
    h, w = dial_crop.shape[:2]
    if h < 40 or w < 40:
        return None

    # Focus on the inner 60% of the dial where the odometer drum window sits
    inner = dial_crop[int(h * 0.20):int(h * 0.80), int(w * 0.20):int(w * 0.80)]
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    norm = clahe.apply(gray)

    # Highlight dark drum bezel / window slot using blackhat + Otsu threshold
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    blackhat = cv2.morphologyEx(norm, cv2.MORPH_BLACKHAT, kernel)
    _, thresh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_angle: Optional[float] = None
    best_score = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (inner.shape[0] * inner.shape[1] * 0.015):
            continue
        (_, _), (rw, rh), raw_angle = cv2.minAreaRect(cnt)
        if rw < 1 or rh < 1:
            continue
        long_side = max(rw, rh)
        short_side = min(rw, rh)
        aspect = long_side / short_side
        if not (2.2 <= aspect <= 7.5):
            continue

        # Convert OpenCV minAreaRect angle to deskew angle in [-45, 45]
        angle = raw_angle if rw >= rh else raw_angle + 90.0
        if angle > 45.0:
            angle -= 90.0
        elif angle < -45.0:
            angle += 90.0

        if abs(angle) <= 40.0 and area > best_score:
            best_score = area
            best_angle = round(angle, 1)

    return best_angle


def enhance_analog_crop(crop: np.ndarray) -> np.ndarray:
    """Upscales and sharpens mechanical drum digits inside a straightened dial crop."""
    upscaled = cv2.resize(crop, None, fx=1.75, fy=1.75, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(upscaled, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    bgr = cv2.cvtColor(cv2.merge((clahe.apply(l_chan), a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(bgr, (0, 0), 1.5)
    return cv2.addWeighted(bgr, 1.4, blur, -0.4, 0)


def _upright_dial_anchor_score(detections: List[Dict[str, Any]], img_h: int) -> int:
    """Rewards detections where 'km/h' sits in the bottom half and '60'/'80' sit in the top half."""
    score = 0
    for d in detections:
        txt = d["text"].strip().upper()
        ys = [pt[1] for pt in d["box"]]
        cy = (sum(ys) / 4.0) / max(float(img_h), 1.0)
        if ("KM/H" in txt or "KMPH" in txt) and cy > 0.55:
            score += 2
        elif txt in ("60", "70", "80") and cy < 0.45:
            score += 1
    return score


def deskew_and_read_analog(
    dial_crop: np.ndarray,
    ocr_fn: Callable[[np.ndarray], List[Dict[str, Any]]],
    parser_fn: Callable[[List[Dict[str, Any]]], Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
    """
    Straightens a tilted analog dial crop, extracts the odometer reading,
    and returns (best_detections, parsed_result, applied_angle_deg).
    """
    est_angle = estimate_drum_tilt_angle(dial_crop)
    candidate_angles: List[float] = [0.0]
    if est_angle is not None and abs(est_angle) >= 2.0:
        candidate_angles.insert(0, est_angle)
    for fallback in (-25.0, 25.0, -12.0, 12.0):
        if all(abs(fallback - a) > 4.0 for a in candidate_angles):
            candidate_angles.append(fallback)

    best_det: List[Dict[str, Any]] = []
    best_ext: Dict[str, Any] = {}
    best_angle = 0.0
    best_rank = (-1, -1, 0.0)

    for angle in candidate_angles:
        rotated = rotate_bound(dial_crop, angle)
        enhanced = enhance_analog_crop(rotated)
        det = ocr_fn(enhanced)
        ext = parser_fn(det)

        odo = ext.get("odometer") if isinstance(ext, dict) else None
        has_odo = 1 if (isinstance(odo, dict) and odo.get("value") is not None) else 0
        conf = float(odo.get("confidence") or 0.0) if has_odo else 0.0
        anchor = _upright_dial_anchor_score(det, enhanced.shape[0])

        rank = (has_odo, anchor, conf)
        if rank > best_rank:
            best_rank = rank
            best_det = det
            best_ext = ext
            best_angle = angle

        # Early exit once upright dial anchors + high-confidence odometer are found
        if has_odo == 1 and anchor >= 1 and conf >= 0.92:
            break

    return best_det, best_ext, best_angle
