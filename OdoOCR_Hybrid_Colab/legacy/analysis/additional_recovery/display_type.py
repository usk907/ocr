"""Conservative odometer display type classification for recovery routing."""

from enum import Enum
import re

import cv2
import numpy as np


class DisplayType(str, Enum):
    DIGITAL = "DIGITAL"
    MECHANICAL = "MECHANICAL"
    UNKNOWN = "UNKNOWN"


def classify_odometer_display(image, detections, extracted=None):
    """Classify the odometer window, never the surrounding speedometer dial.

    Only strong window-specific cues produce a type. Ambiguous instrument
    clusters deliberately return UNKNOWN so both bounded methods can run.
    """
    extracted = extracted or {}
    numeric = [d for d in (detections or []) if re.search(r"\d", str(d.get("text", "")))]
    if not numeric or image is None:
        return DisplayType.UNKNOWN
    h, w = image.shape[:2]
    # Choose likely distance token by numeric length and confidence; short tick
    # labels from a speedometer are excluded from display morphology analysis.
    candidates = [d for d in numeric if len(re.sub(r"\D", "", str(d.get("text", "")))) >= 4]
    if not candidates:
        return DisplayType.UNKNOWN
    d = max(candidates, key=lambda x: (len(re.sub(r"\D", "", str(x.get("text", "")))), float(x.get("confidence", 0))))
    box = np.asarray(d.get("box", []), dtype=np.float32)
    if box.shape != (4, 2):
        return DisplayType.UNKNOWN
    x1, y1 = np.floor(box.min(axis=0)).astype(int)
    x2, y2 = np.ceil(box.max(axis=0)).astype(int)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 12 or y2 - y1 < 8:
        return DisplayType.UNKNOWN
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # LCD windows are commonly low-texture background with crisp, repeated
    # glyph strokes. Mechanical wheels show per-column illumination/seams;
    # require several strong internal vertical transitions before routing.
    col = gray.astype(np.float32).mean(axis=0)
    if col.size < 16:
        return DisplayType.UNKNOWN
    grad = np.abs(np.diff(cv2.GaussianBlur(col.reshape(1, -1), (1, 5), 0).ravel()))
    threshold = max(12.0, float(np.percentile(grad, 85)) * 0.8)
    seams = int(np.count_nonzero(grad > threshold))
    # A labelled visual decimal-wheel cue is specific enough to prioritize drums.
    odo = extracted.get("odometer") if isinstance(extracted, dict) else None
    if isinstance(odo, dict) and odo.get("decimalStatus") == "decimal" and float(odo.get("decimalPlacementConfidence") or 0) >= 0.85:
        return DisplayType.MECHANICAL
    if seams >= max(3, round(crop.shape[1] * 0.035)):
        return DisplayType.MECHANICAL
    # Without wheel seams, a readable multi-digit token in an enclosed narrow
    # region supports digital; the surrounding analog dial is never consulted.
    aspect = crop.shape[1] / max(crop.shape[0], 1)
    if aspect >= 1.35:
        return DisplayType.DIGITAL
    return DisplayType.UNKNOWN
