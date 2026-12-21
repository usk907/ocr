import cv2
import numpy as np
from typing import Any, Dict


_DAY_GAMMA_LUT = np.array([((i / 255.0) ** 1.6) * 255 for i in range(256)], dtype=np.uint8)

_NIGHT_GAMMA_LUT = np.array([((i / 255.0) ** 0.58) * 255 for i in range(256)], dtype=np.uint8)

def decode_and_resize(image_bytes: bytes, max_width: int = 960, source=None) -> np.ndarray:
    if not image_bytes:
        raise ValueError("Empty image data")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("Invalid or unsupported image content") from exc
    if img is None:
        raise ValueError("Invalid or unsupported image content")

    h, w = img.shape[:2]
    if source is not None and w > max_width and h * w <= 4_000_000:
        source.append(img)
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return img

def detect_lighting(img: np.ndarray) -> str:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return "night" if float(gray.mean()) < 75.0 else "day"

def enhance_contrast_and_sharp(img: np.ndarray, clip_limit: float = 2.5) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    merged = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
    bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(bgr, (0, 0), 2.0)
    return cv2.addWeighted(bgr, 1.45, blur, -0.45, 0)

def enhance_adaptive(img: np.ndarray, lighting: str) -> np.ndarray:
    if lighting == "night":
        lifted = cv2.LUT(img, _NIGHT_GAMMA_LUT)
        return enhance_contrast_and_sharp(lifted, clip_limit=3.0)
    darkened = cv2.LUT(img, _DAY_GAMMA_LUT)
    return enhance_contrast_and_sharp(darkened, clip_limit=2.5)

def make_center_dial_zoom(img: np.ndarray, lighting: str) -> np.ndarray:
    h, w = img.shape[:2]
    y1, y2 = int(h * 0.18), int(h * 0.78)
    x1, x2 = int(w * 0.18), int(w * 0.82)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return img
    upscaled = cv2.resize(crop, None, fx=1.75, fy=1.75, interpolation=cv2.INTER_CUBIC)
    return enhance_adaptive(upscaled, lighting)

_TARGET_FIELDS = ("odometer", "trip", "tripA", "tripB")

_FIELD_ALIASES = {"trip_a": "tripA", "trip_b": "tripB"}

def _normalize_extracted_fields(extracted: Dict[str, Any]) -> None:
    for old_key, new_key in _FIELD_ALIASES.items():
        if old_key in extracted:
            val = extracted.pop(old_key)
            if new_key not in extracted or extracted[new_key] is None:
                extracted[new_key] = val

def _is_high_confidence_field(item: Any) -> bool:
    if not isinstance(item, dict) or item.get("value") is None:
        return False
    conf = item.get("confidence")
    return item.get("level") == "high" or (conf is not None and float(conf) >= 0.90)

def _has_field_conflict(item: Dict[str, Any]) -> bool:
    return bool(item.get("unresolvedConflict") or item.get("hasUnclippedConflict") or item.get("hasConflict"))

def _build_extraction_status(doc_type: str, extracted: Dict[str, Any], is_clipped: bool) -> Dict[str, Any]:
    if doc_type.lower() == "odometer":
        high_fields = [
            f
            for f in _TARGET_FIELDS
            if _is_high_confidence_field(extracted.get(f))
            and not (f == "odometer" and is_clipped)
            and not bool(extracted[f].get("requiresReview"))
            and not _has_field_conflict(extracted[f])
        ]
        conflicted_high = any(
            _is_high_confidence_field(extracted.get(f)) and _has_field_conflict(extracted[f])
            for f in _TARGET_FIELDS
        )
        if conflicted_high:
            return {
                "status": "redo",
                "redoRequired": True,
                "message": (
                    "Conflicting digits detected on a distance reading. "
                    "Please retake the photo clearly without glare or blur."
                ),
            }
        if high_fields:
            for field in high_fields:
                extracted[field]["requiresReview"] = False
            return {
                "status": "success",
                "redoRequired": False,
                "message": (
                    "Odometer data extracted successfully."
                    if "odometer" in high_fields
                    else "Dashboard data extracted successfully."
                ),
            }

        odo = extracted.get("odometer")
        if not isinstance(odo, dict) or odo.get("value") is None:
            return {
                "status": "redo",
                "redoRequired": True,
                "message": (
                    "Unable to read the odometer clearly. "
                    "Please retake the photo with the display clearly visible and avoid glare or blur."
                ),
            }
        if is_clipped:
            return {
                "status": "redo",
                "redoRequired": True,
                "message": (
                    "Partial odometer reading detected (leading digits appear cut off by glare). "
                    "Please retake the photo without reflection on the display."
                ),
            }
        if odo.get("decimalStatus") == "ambiguous":
            return {
                "status": "redo",
                "redoRequired": True,
                "message": (
                    "Odometer decimal wheel placement is uncertain. "
                    "Please retake a clearer, upright photo of the odometer."
                ),
            }
        if odo.get("level") == "low" or float(odo.get("confidence") or 0.0) < 0.70:
            return {
                "status": "redo",
                "redoRequired": True,
                "message": (
                    "Odometer reading confidence is too low. "
                    "Please retake the photo clearly with better lighting and no glare."
                ),
            }
        if odo.get("level") == "medium":
            return {
                "status": "success",
                "redoRequired": False,
                "message": "Odometer extracted with medium confidence. Please verify the reading or retake the photo.",
            }
        return {
            "status": "success",
            "redoRequired": False,
            "message": "Odometer data extracted successfully.",
        }

    has_reliable_data = any(
        (
            isinstance(v, dict)
            and v.get("value") is not None
            and v.get("level") in ("medium", "high")
        )
        or (not isinstance(v, dict) and bool(v))
        for v in extracted.values()
    )
    if not has_reliable_data:
        return {
            "status": "redo",
            "redoRequired": True,
            "message": "Unable to extract reliable data from the image. Please retake a clearer photo.",
        }
    return {
        "status": "success",
        "redoRequired": False,
        "message": "Data extracted successfully.",
    }
