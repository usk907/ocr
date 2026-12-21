"""Offline AI-assisted full odometer display bounding-box proposer.

Uses installed local RapidOCR ONNX models (prefers PP-OCRv5 if present locally;
otherwise uses installed PP-OCRv6 local models). Never downloads weights silently
and never auto-approves any box or reading.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata as md
import json
import math
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    from analysis.decimal_wheel import analyze_decimal_wheel as _analyze_decimal_wheel
except Exception:
    _analyze_decimal_wheel = None

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SPEEDO_TICKS = {
    0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90,
    100, 110, 120, 130, 140, 150, 160, 180, 200, 220, 240, 260,
}

# Pure dashboard labels / brands / non-odometer words to exclude as primary clues.
EXCLUDE_WORD_RE = re.compile(
    r"^(?:KM/H|KMPH|MPH|KM|MI|MILES|RPM|X1000|GEAR|SELECT|RESET|SET|MODE|PUSH|LOCK|IGNITION|"
    r"ECONOMY|ECO|HERO|HONDA|SUZUKI|PLATINA|SPLENDOR|BAJAJ|TVS|ROYAL|ENFIELD|TURN|MINDA|"
    r"PGM[- ]?FI|RANGE|AVG|FUEL|BATTERY|SOC|ABS|ON|OFF|AM|PM|N|E|F|H|C|VOLT|TEMP|TIME|"
    r"TOTAL|ODO|TRIP(?:\s*[AB12])?)$",
    re.IGNORECASE,
)
CLOCK_RE = re.compile(r"(?:^|[^0-9])([01]?\d|2[0-3])\s*[:\.]\s*([0-5]\d)(?:\s*(?:am|pm))?(?:[^0-9]|$)", re.IGNORECASE)
CLOCK_AMPM_RE = re.compile(r"\b(1[0-2]|0?[1-9])\s*([0-5]\d)\s*(?:am|pm)\b", re.IGNORECASE)
DATE_RE = re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$")
TEMP_RE = re.compile(r"^-?\d{1,2}(?:\.\d)?\s*[°º]?\s*[CF]$", re.IGNORECASE)
VOLT_RE = re.compile(r"^\d{1,2}(?:\.\d)?\s*V$", re.IGNORECASE)
FUEL_ECON_RE = re.compile(r"(l/100|100\s*km|km/l|mpg)", re.IGNORECASE)
ODO_LABEL_RE = re.compile(r"\b(?:[AO0]D[O0]|TOTAL)\b", re.IGNORECASE)
TRIP_LABEL_RE = re.compile(r"\bTR[I1L]P(?:\s*[AB12])?\b", re.IGNORECASE)
KM_UNIT_RE = re.compile(r"^(?:km|mi|miles)$", re.IGNORECASE)
KMH_RE = re.compile(r"(km\s*/\s*h|kmph|mph)", re.IGNORECASE)
PHONE_RE = re.compile(r"^[6-9]\d{9}$")
TICK_LIST_SET = {str(v) for v in SPEEDO_TICKS}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def backup_annotation_file(output: Path) -> Optional[Path]:
    """Create a timestamped backup beside `output` before mutating it."""
    if not output.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = output.with_name(f"{output.stem}_backup_{stamp}{output.suffix}")
    counter = 1
    while backup.exists():
        backup = output.with_name(f"{output.stem}_backup_{stamp}_{counter}{output.suffix}")
        counter += 1
    shutil.copy2(output, backup)
    return backup


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically so partial writes never corrupt existing labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def forward_point(x: float, y: float, angle: float, w: int, h: int, preview_w: int, preview_h: int) -> Tuple[float, float]:
    """Map an original-image point (x, y) into PIL's rotate(angle, expand=True) preview."""
    theta = math.radians(float(angle))
    c, sn = math.cos(theta), math.sin(theta)
    dx, dy = x - w / 2.0, y - h / 2.0
    return c * dx + sn * dy + preview_w / 2.0, -sn * dx + c * dy + preview_h / 2.0


def inverse_point(x: float, y: float, angle: float, w: int, h: int, preview_w: int, preview_h: int) -> Tuple[float, float]:
    """Map a point from PIL's expanded rotated preview back to original coordinates."""
    theta = math.radians(float(angle))
    c, sn = math.cos(theta), math.sin(theta)
    dx, dy = x - preview_w / 2.0, y - preview_h / 2.0
    return c * dx - sn * dy + w / 2.0, sn * dx + c * dy + h / 2.0


def pil_rotated_size(w: int, h: int, angle: float) -> Tuple[int, int]:
    """Exact expanded size matching PIL Image.rotate(angle, expand=True)."""
    a = float(angle) % 360.0
    if abs(a) < 1e-6 or abs(a - 180.0) < 1e-6:
        return w, h
    if abs(a - 90.0) < 1e-6 or abs(a - 270.0) < 1e-6:
        return h, w
    theta = -math.radians(a)
    c, sn = round(math.cos(theta), 15), round(math.sin(theta), 15)
    cx, cy = w / 2.0, h / 2.0
    tx = c * (-cx) + sn * (-cy) + cx
    ty = -sn * (-cx) + c * (-cy) + cy
    xx, yy = [], []
    for x, y in ((0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))):
        xx.append(c * x + sn * y + tx)
        yy.append(-sn * x + c * y + ty)
    return math.ceil(max(xx)) - math.floor(min(xx)), math.ceil(max(yy)) - math.floor(min(yy))


def map_quad_to_original(
    quad: Sequence[Sequence[float]],
    angle: float,
    orig_w: int,
    orig_h: int,
    preview_w: int,
    preview_h: int,
) -> Tuple[List[List[float]], List[int]]:
    """Map preview-space quad corners to original EXIF-transposed coordinates + clamped xyxy."""
    orig_quad: List[List[float]] = []
    for px, py in quad:
        ox, oy = inverse_point(float(px), float(py), angle, orig_w, orig_h, preview_w, preview_h)
        ox = max(0.0, min(float(orig_w), ox))
        oy = max(0.0, min(float(orig_h), oy))
        orig_quad.append([round(ox, 2), round(oy, 2)])
    xs = [p[0] for p in orig_quad]
    ys = [p[1] for p in orig_quad]
    x1 = max(0, min(orig_w - 1, int(round(min(xs)))))
    y1 = max(0, min(orig_h - 1, int(round(min(ys)))))
    x2 = max(x1 + 1, min(orig_w, int(round(max(xs)))))
    y2 = max(y1 + 1, min(orig_h, int(round(max(ys)))))
    return orig_quad, [x1, y1, x2, y2]


def find_local_ocr_models() -> Dict[str, Any]:
    """Locate installed local RapidOCR ONNX models without triggering downloads.

    Prefers PP-OCRv5 if present locally; falls back to installed PP-OCRv6 local models.
    """
    try:
        import rapidocr
        rapid_ver = md.version("rapidocr")
    except Exception as exc:
        raise RuntimeError(f"rapidocr is not installed or unreadable: {exc}") from exc

    models_dir = Path(rapidocr.__file__).parent / "models"
    if not models_dir.is_dir():
        raise FileNotFoundError(f"RapidOCR models directory not found: {models_dir}")

    onnx_files = sorted(f for f in models_dir.rglob("*.onnx") if f.is_file())
    v5_det = [f for f in onnx_files if "v5" in f.name.lower() and "det" in f.name.lower()]
    v5_rec = [f for f in onnx_files if "v5" in f.name.lower() and "rec" in f.name.lower()]
    v6_det = [f for f in onnx_files if "v6" in f.name.lower() and "det" in f.name.lower()]
    v6_rec = [f for f in onnx_files if "v6" in f.name.lower() and "rec" in f.name.lower()]
    cls_files = [f for f in onnx_files if "cls" in f.name.lower()]

    if v5_det and v5_rec:
        ocr_version, det_path, rec_path, v5_ok = "PP-OCRv5", v5_det[0], v5_rec[0], True
    elif v6_det and v6_rec:
        ocr_version, det_path, rec_path, v5_ok = "PP-OCRv6", v6_det[0], v6_rec[0], False
    else:
        raise FileNotFoundError(
            f"No local PP-OCRv5 or PP-OCRv6 det+rec ONNX models found in {models_dir}. "
            "Refusing to download weights silently."
        )

    return {
        "engine": "rapidocr",
        "engine_version": rapid_ver,
        "ocr_version": ocr_version,
        "ppocr_v5_available": v5_ok,
        "det_model": str(det_path),
        "rec_model": str(rec_path),
        "cls_model": str(cls_files[0]) if cls_files else None,
        "models_dir": str(models_dir),
    }


def load_local_rapidocr(model_info: Optional[Dict[str, Any]] = None) -> Tuple[Any, Dict[str, Any]]:
    """Instantiate RapidOCR strictly against verified local ONNX files (offline)."""
    info = model_info or find_local_ocr_models()
    from rapidocr import RapidOCR

    params: Dict[str, Any] = {
        "Det.model_path": info["det_model"],
        "Rec.model_path": info["rec_model"],
        "Global.use_cls": False,
    }
    if info.get("cls_model"):
        params["Cls.model_path"] = info["cls_model"]
    engine = RapidOCR(params=params)
    return engine, info


def _box_center(box: Sequence[Sequence[float]]) -> Tuple[float, float]:
    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _box_wh(box: Sequence[Sequence[float]]) -> Tuple[float, float]:
    pts = np.asarray(box, dtype=np.float32)
    if pts.shape == (4, 2):
        w = (float(np.linalg.norm(pts[1] - pts[0])) + float(np.linalg.norm(pts[2] - pts[3]))) / 2.0
        h = (float(np.linalg.norm(pts[3] - pts[0])) + float(np.linalg.norm(pts[2] - pts[1]))) / 2.0
        return max(1.0, w), max(1.0, h)
    xs, ys = pts[:, 0], pts[:, 1]
    return max(1.0, float(xs.max() - xs.min())), max(1.0, float(ys.max() - ys.min()))


def _box_angle_deg(box: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(box, dtype=np.float32)
    if pts.shape != (4, 2):
        return 0.0
    dx, dy = float(pts[1][0] - pts[0][0]), float(pts[1][1] - pts[0][1])
    return math.degrees(math.atan2(dy, dx))


def _dist(c1: Tuple[float, float], c2: Tuple[float, float]) -> float:
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


def _is_ascii_digits(text: str) -> bool:
    """True only for non-empty ASCII '0'-'9' strings (rejects Unicode digits like '①')."""
    return bool(text) and text.isascii() and text.isdigit()


def _is_merged_speedo_ticks(digits: str) -> bool:
    """Detect concatenated speedometer markings like '506070' or '6080' or '100120'."""
    if not _is_ascii_digits(digits) or len(digits) < 4:
        return False
    # Try partitioning into ascending speedo ticks (2- or 3-digit ticks)
    def dfs(pos: int, prev: int, parts: int) -> bool:
        if pos == len(digits):
            return parts >= 2
        for step in (2, 3):
            if pos + step > len(digits):
                continue
            chunk = digits[pos : pos + step]
            if chunk.startswith("0"):
                continue
            val = int(chunk)
            if val in SPEEDO_TICKS and val > prev and (prev < 0 or val - prev <= 40):
                if dfs(pos + step, val, parts + 1):
                    return True
        return False

    return dfs(0, -1, 0)


def _strip_leading_speedo_tick(digits: str) -> Optional[str]:
    """If OCR glued a speedo tick onto a 6-digit drum (e.g. '40313422'), return '313422'."""
    if len(digits) not in (7, 8) or not _is_ascii_digits(digits):
        return None
    for k in (2, 3):
        prefix = digits[:k]
        rest = digits[k:]
        if prefix.startswith("0"):
            continue
        if int(prefix) in SPEEDO_TICKS and int(prefix) >= 10 and len(rest) in (5, 6):
            return rest
    return None


def _weighted_char_width(ch: str) -> float:
    if ch in (" ", "/", "-", ":", ".", ","):
        return 0.45
    if ch in ("1", "i", "I", "l", "|"):
        return 0.60
    return 1.0


def _weighted_span_fractions(text: str, start: int, end: int) -> Tuple[float, float]:
    """Compute horizontal fractions using glyph-width weights so thin punctuation doesn't clip digit 1."""
    weights = [_weighted_char_width(ch) for ch in text]
    total = max(1e-6, sum(weights))
    f_start = sum(weights[:start]) / total
    f_end = sum(weights[:end]) / total
    return f_start, f_end


def _trim_quad_horizontally(box: Sequence[Sequence[float]], f_start: float, f_end: float) -> List[List[float]]:
    """Slice quad [tl, tr, br, bl] horizontally along text direction to fractions [f_start, f_end]."""
    pts = np.asarray(box, dtype=np.float32)
    f_start = max(0.0, min(0.95, f_start))
    f_end = max(f_start + 0.05, min(1.0, f_end))
    top = pts[1] - pts[0]
    bot = pts[2] - pts[3]
    tl = pts[0] + top * f_start
    tr = pts[0] + top * f_end
    br = pts[3] + bot * f_end
    bl = pts[3] + bot * f_start
    return [[float(tl[0]), float(tl[1])], [float(tr[0]), float(tr[1])],
            [float(br[0]), float(br[1])], [float(bl[0]), float(bl[1])]]


def _extract_numeric_clue(
    det: Dict[str, Any],
    all_dets: List[Dict[str, Any]],
    img_w: int,
    img_h: int,
) -> Optional[Dict[str, Any]]:
    """Parse an OCR detection into an odometer digit-box clue, or None if noise/label."""
    raw_txt = (det.get("text") or "").strip()
    if not raw_txt:
        return None
    upper = raw_txt.upper()
    box = det["box"]
    conf = float(det.get("confidence") or 0.0)
    cx, cy = _box_center(box)
    bw, bh = _box_wh(box)
    if bw < 6 or bh < 6:
        return None

    # Exclude pure labels, clocks, temps, voltages, dates, fuel economy
    if EXCLUDE_WORD_RE.match(raw_txt):
        return None
    if CLOCK_RE.search(raw_txt) or CLOCK_AMPM_RE.search(raw_txt):
        return None
    if DATE_RE.match(raw_txt) or TEMP_RE.match(raw_txt) or VOLT_RE.match(raw_txt):
        return None
    if KMH_RE.search(raw_txt) or FUEL_ECON_RE.search(raw_txt):
        return None

    # Reject phone numbers / long serials (>= 8 digits)
    for dt in re.findall(r"(?<!\d)\d+(?!\d)", raw_txt):
        if PHONE_RE.match(dt) or len(dt) >= 8:
            # Allow only if 8-digit glued speedo tick + 6-digit odo
            if len(dt) in (7, 8) and _strip_leading_speedo_tick(dt):
                continue
            return None

    has_odo_kw = bool(ODO_LABEL_RE.search(upper))
    has_trip_kw = bool(TRIP_LABEL_RE.search(upper))
    if has_trip_kw and not has_odo_kw:
        return None

    # Extract main numeric span (allowing spaced thousands '172 159' or scratch 'U59776' or '40/256911')
    compact = raw_txt.replace(",", "")
    # Handle slash-joined speedo tick / label prefix like '40/256911' or 'H0/-161214'
    span_start, span_end = 0, len(compact)
    m_slash = re.search(r"/\s*-?\s*([UO]?\d{4,7}(?:\.\d)?)", compact, re.IGNORECASE)
    if m_slash:
        num_str = m_slash.group(1)
        span_start, span_end = m_slash.span(1)
    else:
        # Handle spaced digits inside a single box ('65 165', '172 159', '50 60 70')
        if re.fullmatch(r"\d{1,3}(?:\s+\d{1,3}){1,5}", compact):
            parts = compact.split()
            joined = "".join(parts)
            # Reject ascending speedo tick strings ('50 60 70', '100 120')
            if all(_is_ascii_digits(p) and int(p) in SPEEDO_TICKS for p in parts) and len(parts) >= 2 and all(
                int(parts[i]) < int(parts[i + 1]) for i in range(len(parts) - 1)
            ):
                return None
            if _is_merged_speedo_ticks(joined):
                return None
            num_str = joined
            span_start, span_end = 0, len(compact)
        else:
            m_num = re.search(r"([UO]?\d{3,8}(?:\.\d{1,2})?)", compact, re.IGNORECASE)
            if not m_num:
                # Also accept 1-3 digit fragment only if part of multi-box row merging later
                m_frag = re.fullmatch(r"\d{1,3}", compact)
                if not m_frag:
                    return None
                num_str = m_frag.group(0)
                span_start, span_end = m_frag.span(0)
            else:
                # Reject codes with stray multi-letter words unless known ODO/TOTAL/km/U-scratch
                letters = re.sub(r"[^A-Za-z]", "", compact)
                allowed_letters = bool(has_odo_kw) or letters.lower() in ("", "k", "km", "mi", "miles", "u", "o")
                if not allowed_letters:
                    return None
                num_str = m_num.group(1)
                span_start, span_end = m_num.span(1)

    # Normalize leading scratch U/O on 6-char drum string ('U59776' -> '059776')
    from_scratch_u = False
    if num_str[0:1].upper() in ("U", "O") and _is_ascii_digits(num_str[1:]) and len(num_str) in (5, 6):
        num_str = "0" + num_str[1:]
        from_scratch_u = True

    is_decimal = "." in num_str
    digits_only = num_str.split(".")[0]
    from_speedo_merge = False

    if not is_decimal and len(digits_only) in (7, 8):
        unmerged = _strip_leading_speedo_tick(digits_only)
        if unmerged:
            cut = len(digits_only) - len(unmerged)
            span_start += cut
            num_str = unmerged
            digits_only = unmerged
            from_speedo_merge = True
        else:
            return None

    # Exclude standalone speedo ticks / gear numbers / merged speedo tick strings
    has_unit_inline = bool(re.search(r"\b(?:km|mi|miles)\s*$", compact, re.IGNORECASE)) or compact.lower().endswith("k")
    if not is_decimal and not has_odo_kw and not has_unit_inline:
        if digits_only in TICK_LIST_SET and len(digits_only) <= 3:
            # Keep only flagged as possible fragment if needed for merging
            return None
        if _is_merged_speedo_ticks(digits_only):
            return None
        if len(digits_only) == 1:
            return None

    # Trim box horizontally using weighted glyph widths so thin prefix punctuation ('/', '-') never clips leading '1'
    if span_start > 0 or span_end < len(compact):
        fs, fe = _weighted_span_fractions(compact, span_start, span_end)
        # Keep slight safety margin left when prefix was present (protects leading narrow '1')
        if span_start > 0:
            char_frac = 1.0 / max(1, len(compact))
            fs = max(0.0, fs - 0.18 * char_frac)
        trimmed_box = _trim_quad_horizontally(box, fs, fe)
    else:
        trimmed_box = [[float(p[0]), float(p[1])] for p in box]

    # Check if box is vertical (sideways text inside this orientation -> less trustworthy than horizontal)
    tw, th = _box_wh(trimmed_box)
    if len(digits_only) >= 4 and th > tw * 1.25:
        return None

    # Reject bottom keychain zone (>82% height) when dial/LCD anchors exist above
    if img_h > 0 and cy / img_h > 0.84 and not has_odo_kw:
        return None

    # Check proximity to clock tokens
    clock_conflict = False
    for other in all_dets:
        otxt = (other.get("text") or "").strip()
        if CLOCK_RE.search(otxt) or CLOCK_AMPM_RE.search(otxt):
            ocx, ocy = _box_center(other["box"])
            if _dist((cx, cy), (ocx, ocy)) < max(bh, 12.0) * 0.9:
                clock_conflict = True
    if clock_conflict:
        return None

    return {
        "raw": num_str,
        "digits_only": digits_only,
        "is_decimal": is_decimal,
        "confidence": conf,
        "box": trimmed_box,
        "orig_det_box": box,
        "center": _box_center(trimmed_box),
        "width": tw,
        "height": th,
        "angle": _box_angle_deg(trimmed_box),
        "has_odo_kw": has_odo_kw,
        "has_unit_inline": has_unit_inline,
        "from_speedo_merge": from_speedo_merge,
        "from_scratch_u": from_scratch_u,
        "is_fragment": len(digits_only) <= 3 and not is_decimal and not has_odo_kw,
    }


def _merge_digit_clues(clues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge nearby same-row digit boxes (e.g. '65' + '165', '172' + '159') into full rows."""
    if not clues:
        return []
    ordered = sorted(clues, key=lambda c: c["center"][0])
    groups: List[List[Dict[str, Any]]] = []

    for c in ordered:
        placed = False
        for g in groups:
            last = g[-1]
            # Must share similar height, baseline, and angle
            h_ratio = max(c["height"], last["height"]) / max(1.0, min(c["height"], last["height"]))
            if h_ratio > 1.75:
                continue
            ang_diff = abs(((c["angle"] - last["angle"] + 180.0) % 360.0) - 180.0)
            if ang_diff > 18.0:
                continue
            dy = abs(c["center"][1] - last["center"][1])
            if dy > 0.55 * max(c["height"], last["height"]):
                continue
            # Gap between right edge of last and left edge of c
            last_max_x = max(p[0] for p in last["box"])
            cur_min_x = min(p[0] for p in c["box"])
            gap = cur_min_x - last_max_x
            avg_char_w = (last["width"] / max(1, len(last["raw"]))) * 0.5 + (c["width"] / max(1, len(c["raw"]))) * 0.5
            max_gap = max(1.8 * avg_char_w, 1.15 * max(c["height"], last["height"]))
            if -0.35 * max(c["height"], last["height"]) <= gap <= max_gap:
                # Reject merging if both are decimals (e.g. separate trip + range)
                if last["is_decimal"] and c["is_decimal"]:
                    continue
                # Combined digit string must not exceed 7 digits
                joined = last["raw"].replace(".", "") + c["raw"].replace(".", "")
                if len(joined) > 7:
                    continue
                # Reject merging ascending speedo ticks
                if _is_merged_speedo_ticks(joined):
                    continue
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])

    merged: List[Dict[str, Any]] = []
    for g in groups:
        if len(g) == 1:
            merged.append(g[0])
            continue
        pts = np.vstack([np.asarray(item["box"], dtype=np.float32) for item in g])
        avg_ang = float(np.median([item["angle"] for item in g]))
        rad = math.radians(-avg_ang)
        ca, sa = math.cos(rad), math.sin(rad)
        rot = np.column_stack([pts[:, 0] * ca - pts[:, 1] * sa, pts[:, 0] * sa + pts[:, 1] * ca])
        rx1, ry1 = float(rot[:, 0].min()), float(rot[:, 1].min())
        rx2, ry2 = float(rot[:, 0].max()), float(rot[:, 1].max())
        # Map back from row basis to frame coordinates
        inv_r = math.radians(avg_ang)
        ci, si = math.cos(inv_r), math.sin(inv_r)
        quad = [
            [rx1 * ci - ry1 * si, rx1 * si + ry1 * ci],
            [rx2 * ci - ry1 * si, rx2 * si + ry1 * ci],
            [rx2 * ci - ry2 * si, rx2 * si + ry2 * ci],
            [rx1 * ci - ry2 * si, rx1 * si + ry2 * ci],
        ]
        raw_joined = "".join(item["raw"] for item in g)
        dig_only = raw_joined.split(".")[0]
        if _is_merged_speedo_ticks(dig_only):
            continue
        w, h = _box_wh(quad)
        merged.append({
            "raw": raw_joined,
            "digits_only": dig_only,
            "is_decimal": any(item["is_decimal"] for item in g),
            "confidence": float(np.mean([item["confidence"] for item in g])),
            "box": quad,
            "orig_det_box": quad,
            "center": _box_center(quad),
            "width": w,
            "height": h,
            "angle": avg_ang,
            "has_odo_kw": any(item["has_odo_kw"] for item in g),
            "has_unit_inline": any(item["has_unit_inline"] for item in g),
            "from_speedo_merge": any(item["from_speedo_merge"] for item in g),
            "from_scratch_u": any(item["from_scratch_u"] for item in g),
            "is_fragment": False,
        })
    return merged


def _context_stats(all_dets: List[Dict[str, Any]]) -> Dict[str, Any]:
    odo_labels = []
    trip_labels = []
    km_labels = []
    excl_boxes = []
    tick_count = 0
    has_kmh = False
    for d in all_dets:
        txt = (d.get("text") or "").strip()
        upper = txt.upper()
        box = d["box"]
        if ODO_LABEL_RE.search(upper):
            odo_labels.append(box)
        if TRIP_LABEL_RE.search(upper):
            trip_labels.append(box)
        if KM_UNIT_RE.match(txt):
            km_labels.append(box)
        if KMH_RE.search(upper):
            has_kmh = True
            excl_boxes.append(box)
        if _is_ascii_digits(txt) and int(txt) in SPEEDO_TICKS and len(txt) <= 3:
            tick_count += 1
            excl_boxes.append(box)
        if CLOCK_RE.search(txt) or CLOCK_AMPM_RE.search(txt) or EXCLUDE_WORD_RE.match(txt):
            if not ODO_LABEL_RE.search(upper):
                excl_boxes.append(box)
    return {
        "odo_labels": odo_labels,
        "trip_labels": trip_labels,
        "km_labels": km_labels,
        "excl_boxes": excl_boxes,
        "tick_count": tick_count,
        "has_kmh": has_kmh,
        "is_dial": tick_count >= 2 or (has_kmh and tick_count >= 1),
    }


def _near_label(cand_center: Tuple[float, float], labels: List[Sequence[Sequence[float]]], bh: float) -> float:
    if not labels:
        return float("inf")
    return min(_dist(cand_center, _box_center(lb)) for lb in labels)


def _expand_for_full_display(
    frame_bgr: np.ndarray,
    cand: Dict[str, Any],
    ctx: Dict[str, Any],
) -> Tuple[List[List[float]], bool, bool, bool]:
    """Expand merged digit-row quad slightly to cover full display + any missed tenths/left wheel.

    Never blindly expands across 'km', speedo ticks, or unrelated labels.
    Returns (expanded_quad, expanded_left, expanded_right, includes_fractional_wheel).
    """
    h_img, w_img = frame_bgr.shape[:2]
    pts = np.asarray(cand["box"], dtype=np.float32)
    tl, tr, br, bl = pts
    vec_x = ((tr - tl) + (br - bl)) / 2.0
    vec_y = ((bl - tl) + (br - tr)) / 2.0
    bw = max(1.0, float(np.linalg.norm(vec_x)))
    bh = max(1.0, float(np.linalg.norm(vec_y)))
    ux = vec_x / bw
    uy = vec_y / bh

    n_chars = max(1, len(cand["raw"].replace(".", "")))
    char_w = bw / n_chars

    # Default tight clean padding around digits so borders aren't clipped.
    pad_l = 0.08 * char_w
    pad_r = 0.08 * char_w
    pad_t = 0.08 * bh
    pad_b = 0.08 * bh
    expanded_left = False
    expanded_right = False
    has_frac_wheel = bool(cand["is_decimal"])

    # Compute distance budget along ux before colliding with any label/tick/km box.
    def _max_safe_ext(origin: np.ndarray, direction: np.ndarray, limit: float) -> float:
        safe = limit
        for eb in ctx["km_labels"] + ctx["excl_boxes"]:
            ecx, ecy = _box_center(eb)
            ew, eh = _box_wh(eb)
            rel = np.array([ecx, ecy], dtype=np.float32) - origin
            proj_x = float(np.dot(rel, direction))
            proj_y = abs(float(np.dot(rel, uy)))
            if proj_x > 0 and proj_y < max(bh, eh) * 0.9:
                safe = min(safe, max(0.0, proj_x - ew * 0.55 - 2.0))
        return safe

    center_right = (tr + br) / 2.0
    center_left = (tl + bl) / 2.0
    max_r = _max_safe_ext(center_right, ux, char_w * 1.25)
    max_l = _max_safe_ext(center_left, -ux, char_w * 1.15)

    # Probe rectified horizontal strip around candidate to detect:
    #   (a) missed right white fractional/tenths wheel (even when OCR says 6 digits, e.g. glued gear tick '2' + 5 drum digits)
    #   (b) missed dark-housing left digit wheel (e.g. narrow leading '1' clipped by slash prefix)
    #   (c) leading bright-dial gear tick ('2') outside the dark drum bezel
    if ctx["is_dial"] and n_chars in (5, 6) and not cand["is_decimal"]:
        already_has_bright_last = False
        trimmed_leading_tick = False
        if n_chars == 6:
            # Prefer read-only visual decimal-wheel analysis (handles white-on-dark drums like 277224 cleanly).
            if _analyze_decimal_wheel is not None:
                dw = _analyze_decimal_wheel(frame_bgr, cand["box"], num_digits=n_chars)
                if dw.get("hasDecimalWheel"):
                    already_has_bright_last = True
                    has_frac_wheel = True

            src0 = np.array([tl, tr, br, bl], dtype=np.float32)
            ow0, oh0 = 240, 60
            dst0 = np.array([[0, 0], [ow0 - 1, 0], [ow0 - 1, oh0 - 1], [0, oh0 - 1]], dtype=np.float32)
            strip0 = cv2.warpPerspective(frame_bgr, cv2.getPerspectiveTransform(src0, dst0), (ow0, oh0), borderMode=cv2.BORDER_REPLICATE)
            g0_full = cv2.cvtColor(strip0, cv2.COLOR_BGR2GRAY)
            g0 = g0_full[10:50, :]

            if _analyze_decimal_wheel is not None:
                dw = _analyze_decimal_wheel(frame_bgr, cand["box"], num_digits=n_chars)
                if dw.get("hasDecimalWheel"):
                    already_has_bright_last = True
                    has_frac_wheel = True
            else:
                ref_med0 = float(np.median(g0[:, :200]))
                last_med0 = float(np.median(g0[:, 200:]))
                last_rng0 = float(np.percentile(g0[:, 200:], 90) - np.percentile(g0[:, 200:], 10))
                if abs(last_med0 - ref_med0) >= 32.0 and last_rng0 >= 30.0:
                    already_has_bright_last = True
                    has_frac_wheel = True

            # Trim leading printed gear-arc tick ('1'..'4') glued left of the dark drum bezel.
            if cand["raw"][0] in ("1", "2", "3", "4"):
                c0_med = float(np.median(g0[:, :38]))
                body_med = float(np.median(g0[:, 42:205]))
                bright_dial_tick = (not already_has_bright_last) and (c0_med - body_med >= 40.0 and body_med < 110.0)
                # Dark-bezel arc-intrusion tick: top band crosses bright speedo arc while upper digit stroke is short/low.
                thr_body = float(np.percentile(g0_full[12:50, 40:200], 75))
                top_hi = [float((g0_full[0:10, i * 40 + 4 : (i + 1) * 40 - 4] >= thr_body).mean()) for i in range(5)]
                up_hi = [float((g0_full[12:27, i * 40 + 4 : (i + 1) * 40 - 4] >= thr_body).mean()) for i in range(5)]
                arc_intrusion_tick = (
                    top_hi[0] >= 0.25
                    and float(np.median(top_hi[1:])) <= 0.05
                    and up_hi[0] <= float(np.median(up_hi[1:])) * 0.72
                )
                if bright_dial_tick or arc_intrusion_tick:
                    pad_l = -char_w * 0.85
                    trimmed_leading_tick = True

        probe_l = (
            min(max_l, char_w * 1.05)
            if (not trimmed_leading_tick and (n_chars <= 5 or (cand["raw"][0] not in ("1", "2", "3", "4") and not already_has_bright_last)))
            else 0.0
        )
        probe_r = min(max_r, char_w * 1.20) if not already_has_bright_last else 0.0
        if probe_r >= char_w * 0.55 or probe_l >= char_w * 0.55:
            p_tl = tl - ux * probe_l - uy * (0.05 * bh)
            p_tr = tr + ux * probe_r - uy * (0.05 * bh)
            p_br = br + ux * probe_r + uy * (0.05 * bh)
            p_bl = bl - ux * probe_l + uy * (0.05 * bh)
            src = np.array([p_tl, p_tr, p_br, p_bl], dtype=np.float32)
            out_h = 48
            out_w = max(48, int(round(out_h * (bw + probe_l + probe_r) / max(bh * 1.1, 1.0))))
            dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(src, dst)
            strip = cv2.warpPerspective(frame_bgr, M, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE)
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            mid = gray[int(out_h * 0.20) : int(out_h * 0.80), :]
            scale_px = out_w / max(bw + probe_l + probe_r, 1.0)
            core_x1 = int(round(probe_l * scale_px))
            core_x2 = int(round((probe_l + bw) * scale_px))
            core_band = mid[:, max(0, core_x1) : min(out_w, core_x2)]
            if core_band.size > 0:
                core_med = float(np.median(core_band))
                core_p20 = float(np.percentile(core_band, 20))

                # Right white tenths wheel check (bright cell with dark digit ink inside)
                if probe_r >= char_w * 0.55:
                    rc = mid[:, min(out_w - 2, core_x2 + 1) : out_w]
                    if rc.shape[1] >= 8:
                        r_p80 = float(np.percentile(rc, 80))
                        r_p15 = float(np.percentile(rc, 15))
                        r_contrast = r_p80 - r_p15
                        if (r_p80 - core_med >= 35.0 or (core_p20 < 85.0 and r_p80 > 155.0)) and r_contrast >= 45.0:
                            pad_r = max(pad_r, probe_r)
                            expanded_right = True
                            has_frac_wheel = True

                # Left dark-housing missing wheel check (only when core itself is dark drum)
                if probe_l >= char_w * 0.55 and core_p20 < 95.0:
                    lc = mid[:, 0 : max(2, core_x1 - 1)]
                    if lc.shape[1] >= 8:
                        l_p20 = float(np.percentile(lc, 20))
                        l_p90 = float(np.percentile(lc, 90))
                        if l_p20 < core_p20 + 28.0 and (l_p90 - l_p20) >= 65.0:
                            pad_l = max(pad_l, min(probe_l, char_w * 0.95))
                            expanded_left = True

    # Ensure padding doesn't overshoot adjacent excluded tokens
    if not expanded_right:
        pad_r = min(pad_r, max_r)
    if not expanded_left:
        pad_l = min(pad_l, max_l)

    e_tl = tl - ux * pad_l - uy * pad_t
    e_tr = tr + ux * pad_r - uy * pad_t
    e_br = br + ux * pad_r + uy * pad_b
    e_bl = bl - ux * pad_l + uy * pad_b

    quad = [
        [float(np.clip(e_tl[0], 0, w_img)), float(np.clip(e_tl[1], 0, h_img))],
        [float(np.clip(e_tr[0], 0, w_img)), float(np.clip(e_tr[1], 0, h_img))],
        [float(np.clip(e_br[0], 0, w_img)), float(np.clip(e_br[1], 0, h_img))],
        [float(np.clip(e_bl[0], 0, w_img)), float(np.clip(e_bl[1], 0, h_img))],
    ]
    return quad, expanded_left, expanded_right, has_frac_wheel


def _score_candidate(cand: Dict[str, Any], ctx: Dict[str, Any], img_w: int, img_h: int) -> Tuple[float, str]:
    """Score a merged display-box candidate conservatively in [0, 0.99]."""
    digits = cand["digits_only"]
    n_dig = len(digits)
    ocr_c = float(cand["confidence"])
    if n_dig < 3:
        return 0.0, "too_few_digits"

    # Proximity to ODO/TOTAL vs TRIP labels
    d_odo = _near_label(cand["center"], ctx["odo_labels"], cand["height"])
    d_trip = _near_label(cand["center"], ctx["trip_labels"], cand["height"])
    near_odo = cand["has_odo_kw"] or d_odo <= max(cand["height"] * 4.5, 160.0)
    near_trip = (not near_odo) and (d_trip <= max(cand["height"] * 2.5, 85.0)) and (d_trip < d_odo * 0.7)

    if near_trip:
        return 0.0, "trip_meter_excluded"
    if n_dig == 3 and not near_odo:
        return 0.0, "short_unlabelled_candidate"
    if cand["is_decimal"] and float(cand["raw"]) < 1000 and not near_odo and ctx["is_dial"] is False:
        return 0.0, "likely_trip_decimal"

    ratio = cand["width"] / max(cand["height"], 1.0)
    if not (1.15 <= ratio <= 9.5):
        return 0.0, "invalid_box_geometry"

    score = ocr_c * 0.55
    if 5 <= n_dig <= 6:
        score += 0.24
    elif n_dig == 4:
        score += 0.12 if (near_odo or cand["has_unit_inline"] or ctx["is_dial"]) else 0.02
    elif n_dig == 3 and near_odo:
        score += 0.14
    if near_odo:
        score += 0.14
    elif cand["has_unit_inline"]:
        score += 0.09
    elif ctx["is_dial"]:
        score += 0.08
    if ctx["km_labels"] and _near_label(cand["center"], ctx["km_labels"], cand["height"]) <= cand["height"] * 3.5:
        score += 0.05
    if cand.get("from_speedo_merge"):
        score -= 0.06
    if cand.get("from_scratch_u"):
        score -= 0.08
    if ratio < 1.5:
        score -= 0.08
    if ocr_c < 0.65:
        score -= 0.12

    return round(max(0.0, min(0.99, score)), 3), ""


def _enhance_clahe_bgr(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _detect_lighting(img_bgr: np.ndarray) -> str:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_l = float(gray.mean())
    if mean_l < 75:
        return "night"
    if mean_l > 100:
        return "day"
    return "unclear"


def _bbox_overlap_ratio(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / area_b


def _orientation_upright_score(dets: List[Dict[str, Any]], img_h: int) -> float:
    """Reward upright dial/LCD landmarks so upright 0° beats upside-down 180° misreads of speedo ticks."""
    sc = 0.0
    for d in dets:
        txt = (d.get("text") or "").strip()
        upper = txt.upper()
        conf = float(d.get("confidence") or 0.0)
        if conf < 0.70:
            continue
        _, cy = _box_center(d["box"])
        if KMH_RE.search(upper):
            sc += 2.0 if cy > img_h * 0.45 else -1.0
        elif ODO_LABEL_RE.search(upper) or TRIP_LABEL_RE.search(upper):
            sc += 1.5
        elif _is_ascii_digits(txt) and int(txt) in SPEEDO_TICKS and len(txt) <= 3:
            val = int(txt)
            if val in (50, 60, 70, 80, 90) and cy < img_h * 0.50:
                sc += 0.4
            elif val in (10, 20, 130, 140, 160, 180, 200) and cy > img_h * 0.50:
                sc += 0.3
            elif val in (60, 70, 80) and cy > img_h * 0.60:
                sc -= 0.4
    return round(sc, 3)


def _analyze_frame(
    frame_bgr: np.ndarray,
    dets: List[Dict[str, Any]],
    excluded_tick_orig_boxes: Optional[List[List[int]]] = None,
    angle: float = 0.0,
    orig_w: int = 0,
    orig_h: int = 0,
    preview_w: int = 0,
    preview_h: int = 0,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Extract best full-display proposal from detections on one oriented frame."""
    if not dets:
        return None, "no_text_detected"
    h, w = frame_bgr.shape[:2]
    ctx = _context_stats(dets)

    clues = []
    for d in dets:
        clue = _extract_numeric_clue(d, dets, w, h)
        if clue is not None:
            clues.append(clue)

    if not clues:
        # Explain why nothing survived
        if any(CLOCK_RE.search(d.get("text", "")) for d in dets):
            return None, "possible_clock_only"
        if ctx["trip_labels"] and not ctx["odo_labels"]:
            return None, "trip_only_no_odometer"
        return None, "only_noise_speedo_or_labels_detected"

    merged = _merge_digit_clues(clues)
    scored: List[Tuple[float, Dict[str, Any]]] = []
    last_reason = "no_valid_display_candidate"
    for m in merged:
        if m.get("is_fragment") and len(m["digits_only"]) <= 3 and not m["has_odo_kw"]:
            last_reason = "only_short_fragments"
            continue
        sc, reason = _score_candidate(m, ctx, w, h)
        if reason:
            last_reason = reason
            continue
        if excluded_tick_orig_boxes and orig_w > 0 and orig_h > 0:
            _, cand_orig_xyxy = map_quad_to_original(m["box"], angle, orig_w, orig_h, preview_w, preview_h)
            hits_ticks = sum(1 for tb in excluded_tick_orig_boxes if _bbox_overlap_ratio(cand_orig_xyxy, tb) >= 0.55)
            if hits_ticks >= 2:
                last_reason = "overlaps_speedo_tick_arc"
                continue
        scored.append((sc, m))

    if not scored:
        return None, last_reason

    best_score, best_cand = max(scored, key=lambda pair: (pair[0], len(pair[1]["digits_only"]), pair[1]["confidence"]))
    if best_score < 0.45:
        return None, "low_confidence_candidate"

    exp_quad, exp_l, exp_r, has_frac = _expand_for_full_display(frame_bgr, best_cand, ctx)
    meter_type = "mechanical" if ctx["is_dial"] else ("digital" if (ctx["odo_labels"] or best_cand["is_decimal"]) else "unknown")

    return {
        "quad_preview": exp_quad,
        "confidence": best_score,
        "ocr_confidence": round(float(best_cand["confidence"]), 3),
        "ocr_text_clue": best_cand["raw"],
        "meter_type": meter_type,
        "includes_fractional_wheel": has_frac,
        "expanded_left": exp_l,
        "expanded_right": exp_r,
        "is_dial": ctx["is_dial"],
    }, ""


def _default_run_ocr(engine: Any, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
    res = engine(frame_bgr, use_cls=False)
    if not res or not res.txts:
        return []
    out = []
    for box, txt, sc in zip(res.boxes, res.txts, res.scores):
        out.append({"text": str(txt), "confidence": round(float(sc), 3), "box": np.asarray(box, dtype=np.float32).tolist()})
    return out


def propose_display_box(
    original_pil: Image.Image,
    preferred_angle: float = 0.0,
    ocr_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
    engine: Any = None,
    model_info: Optional[Dict[str, Any]] = None,
    image_path: Optional[Path] = None,
    image_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Propose one pending full-display bounding box in original EXIF-transposed coordinates.

    Always sets approved=False. Never invents a box if no reliable proposal exists.
    """
    t0 = time.perf_counter()
    if ocr_fn is None:
        if engine is None:
            engine, model_info = load_local_rapidocr(model_info)
        ocr_fn = lambda arr: _default_run_ocr(engine, arr)

    orig_w, orig_h = original_pil.size
    orig_bgr = cv2.cvtColor(np.asarray(original_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    lighting = _detect_lighting(orig_bgr)
    ocr_ver = (model_info or {}).get("ocr_version", "PP-OCRv6")

    # Orientation order: try user's preview angle first, then orthogonal fallbacks.
    pref = int(round(float(preferred_angle))) % 360
    angles_to_try = [pref]
    for a in (0, 270, 90, 180):
        if all(min((a - x) % 360, (x - a) % 360) > 10 for x in angles_to_try):
            angles_to_try.append(a)

    best_hit: Optional[Dict[str, Any]] = None
    best_angle = pref
    best_pw, best_ph = orig_w, orig_h
    best_rank = -1.0
    last_reason = "no_text_detected"
    tried_frames: List[Tuple[int, np.ndarray, int, int, List[Dict[str, Any]]]] = []
    tick_orig_boxes: List[List[int]] = []

    def _collect_tick_boxes(dets_list: List[Dict[str, Any]], ang_val: float, pw_val: int, ph_val: int) -> None:
        # Collect high-conf speedometer markings (e.g. '60', '70', '80', '70 80') in original image coords
        for d in dets_list:
            txt = (d.get("text") or "").strip()
            conf = float(d.get("confidence") or 0.0)
            if conf < 0.85:
                continue
            parts = txt.split()
            is_tick = (_is_ascii_digits(txt) and int(txt) in SPEEDO_TICKS and len(txt) <= 3 and int(txt) >= 10) or (
                len(parts) >= 2 and all(_is_ascii_digits(p) and int(p) in SPEEDO_TICKS for p in parts)
            )
            if is_tick:
                _, t_xyxy = map_quad_to_original(d["box"], ang_val, orig_w, orig_h, pw_val, ph_val)
                tick_orig_boxes.append(t_xyxy)

    for ang in angles_to_try:
        prev_pil = original_pil.rotate(ang, expand=True) if ang != 0 else original_pil
        pw, ph = prev_pil.size
        frame_bgr = cv2.cvtColor(np.asarray(prev_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        dets = ocr_fn(frame_bgr)
        tried_frames.append((ang, frame_bgr, pw, ph, dets))
        ori_sc = _orientation_upright_score(dets, ph)
        if ori_sc >= 0.8:
            _collect_tick_boxes(dets, ang, pw, ph)
        hit, reason = _analyze_frame(
            frame_bgr, dets,
            excluded_tick_orig_boxes=tick_orig_boxes,
            angle=ang, orig_w=orig_w, orig_h=orig_h, preview_w=pw, preview_h=ph,
        )
        if hit is not None:
            rank = hit["confidence"] + 0.05 * max(-2.0, min(3.0, ori_sc))
            if best_hit is None or rank > best_rank:
                best_hit, best_angle, best_pw, best_ph, best_rank = hit, ang, pw, ph, rank
            # Fast exit only when positive upright evidence confirms orientation
            if best_hit["confidence"] >= 0.72 and ori_sc > 0.0:
                break
        else:
            last_reason = reason

    # Re-filter winning hit against all collected upright speedo-tick boxes (guards 180° discovered before 0°).
    if best_hit is not None and tick_orig_boxes:
        _, win_xyxy = map_quad_to_original(best_hit["quad_preview"], best_angle, orig_w, orig_h, best_pw, best_ph)
        if sum(1 for tb in tick_orig_boxes if _bbox_overlap_ratio(win_xyxy, tb) >= 0.55) >= 2:
            best_hit = None
            best_rank = -1.0
            last_reason = "overlaps_speedo_tick_arc"

    # Re-evaluate all tried frames once full upright tick map is known (if winner was rejected or missing)
    if best_hit is None:
        for ang, frame_bgr, pw, ph, dets in tried_frames:
            ori_sc = _orientation_upright_score(dets, ph)
            hit, reason = _analyze_frame(
                frame_bgr, dets,
                excluded_tick_orig_boxes=tick_orig_boxes,
                angle=ang, orig_w=orig_w, orig_h=orig_h, preview_w=pw, preview_h=ph,
            )
            if hit is not None:
                rank = hit["confidence"] + 0.05 * max(-2.0, min(3.0, ori_sc))
                if best_hit is None or rank > best_rank:
                    best_hit, best_angle, best_pw, best_ph, best_rank = hit, ang, pw, ph, rank

    # One bounded CLAHE contrast-lift retry on the most text-rich orientation if no strong hit yet
    if best_hit is None or best_hit["confidence"] < 0.62:
        rich_ang, rich_bgr, rpw, rph, rich_dets = max(tried_frames, key=lambda x: (_orientation_upright_score(x[4], x[3]), len(x[4])))
        enh_dets = ocr_fn(_enhance_clahe_bgr(rich_bgr))
        hit_enh, reason_enh = _analyze_frame(
            rich_bgr, enh_dets,
            excluded_tick_orig_boxes=tick_orig_boxes,
            angle=rich_ang, orig_w=orig_w, orig_h=orig_h, preview_w=rpw, preview_h=rph,
        )
        if hit_enh is not None:
            ori_sc = _orientation_upright_score(enh_dets, rph)
            rank_enh = hit_enh["confidence"] + 0.05 * max(-2.0, min(3.0, ori_sc))
            if best_hit is None or rank_enh > best_rank:
                best_hit, best_angle, best_pw, best_ph, best_rank = hit_enh, rich_ang, rpw, rph, rank_enh
        elif best_hit is None:
            last_reason = reason_enh

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    base_record: Dict[str, Any] = {
        "image": str(image_path.resolve()) if image_path else "",
        "sha256": image_sha256 or (sha256_file(image_path) if image_path else ""),
        "width": orig_w,
        "height": orig_h,
        "meter_type": "unknown",
        "lighting": lighting,
        "approved": False,
        "source": f"ai_{ocr_ver.lower().replace('-', '_')}",
        "ocr_version": ocr_ver,
        "elapsed_ms": elapsed_ms,
    }

    if best_hit is None:
        base_record.update({
            "bbox_xyxy": None,
            "quad_xy": None,
            "rotation_degrees": pref,
            "proposed_rotation_degrees": pref,
            "status": "needs_manual_box",
            "confidence": 0.0,
            "ocr_confidence": 0.0,
            "ocr_text_clue": "",
            "includes_fractional_wheel": False,
            "expanded_left": False,
            "expanded_right": False,
            "failure_reason": last_reason,
        })
        return base_record

    orig_quad, orig_bbox = map_quad_to_original(best_hit["quad_preview"], best_angle, orig_w, orig_h, best_pw, best_ph)
    base_record.update({
        "bbox_xyxy": orig_bbox,
        "quad_xy": orig_quad,
        "rotation_degrees": best_angle,
        "proposed_rotation_degrees": best_angle,
        "meter_type": best_hit["meter_type"],
        "status": "pending",
        "confidence": best_hit["confidence"],
        "ocr_confidence": best_hit["ocr_confidence"],
        "ocr_text_clue": best_hit["ocr_text_clue"],
        "includes_fractional_wheel": best_hit["includes_fractional_wheel"],
        "expanded_left": best_hit["expanded_left"],
        "expanded_right": best_hit["expanded_right"],
        "failure_reason": "",
    })
    return base_record


def render_review_overlay(
    original_pil: Image.Image,
    rec: Dict[str, Any],
    out_path: Path,
    max_panel_side: int = 960,
) -> None:
    """Save compact side-by-side overlay (original left, rotated preview right) for visual review."""
    w, h = original_pil.size
    ang = int(rec.get("proposed_rotation_degrees", rec.get("rotation_degrees", 0))) % 360
    rot = original_pil.rotate(ang, expand=True) if ang != 0 else original_pil.copy()
    pw, ph = rot.size

    def _scale(im_w: int, im_h: int) -> float:
        m = max(im_w, im_h)
        return min(1.0, max_panel_side / float(m)) if m > 0 else 1.0

    sl = _scale(w, h)
    sr = _scale(pw, ph)
    left = original_pil.resize((max(1, round(w * sl)), max(1, round(h * sl)))) if sl < 1.0 else original_pil.copy()
    right = rot.resize((max(1, round(pw * sr)), max(1, round(ph * sr)))) if sr < 1.0 else rot
    dl, dr = ImageDraw.Draw(left), ImageDraw.Draw(right)

    st = rec.get("status", "approved" if rec.get("approved") else "pending")
    quad_col = (0, 255, 102) if (st == "approved" or rec.get("approved")) else (255, 179, 0)
    if rec.get("bbox_xyxy"):
        x1, y1, x2, y2 = rec["bbox_xyxy"]
        dl.rectangle([x1 * sl, y1 * sl, x2 * sl, y2 * sl], outline=(255, 110, 0), width=2)
        quad = rec.get("quad_xy") or [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        dl.polygon([(q[0] * sl, q[1] * sl) for q in quad], outline=quad_col, width=3)
        rpts = [forward_point(q[0], q[1], ang, w, h, pw, ph) for q in quad]
        dr.polygon([(px * sr, py * sr) for px, py in rpts], outline=quad_col, width=3)

    name = Path(rec.get("image", "")).name
    label = (
        f"{name} | {st} | rot={ang} | conf={rec.get('confidence')} | "
        f"clue={rec.get('ocr_text_clue', '')!r} | fw={rec.get('includes_fractional_wheel', False)} | "
        f"{rec.get('failure_reason', '')}"
    )
    dl.rectangle([0, 0, left.width, 24], fill=(0, 0, 0))
    dl.text((5, 5), label[:140], fill=(255, 255, 255))
    dr.rectangle([0, 0, right.width, 24], fill=(0, 0, 0))
    dr.text((5, 5), f"Rotated {ang} deg", fill=quad_col)

    canvas = Image.new("RGB", (left.width + right.width + 6, max(left.height, right.height)), (32, 33, 36))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + 6, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=85)


def run_batch_proposals(
    image_paths: Sequence[Path],
    output_json: Path,
    report_dir: Optional[Path] = None,
    overlays_dir: Optional[Path] = None,
    limit: int = 0,
    reprocess_pending: bool = False,
    ocr_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
    model_info: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run resumable AI-assisted display-box batch mode with duplicate-hash reuse.

    - Backs up existing `output_json` before first modification.
    - Preserves all existing approved annotations intact.
    - Saves progress atomically after every image.
    - Writes CSV and JSON batch reports and optional side-by-side review overlays.
    """
    existing_data: Dict[str, Any] = {"version": 1, "annotations": {}}
    if output_json.exists():
        loaded = json.loads(output_json.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("annotations"), dict):
            existing_data = loaded
    annotations: Dict[str, Dict[str, Any]] = existing_data["annotations"]

    engine = None
    if ocr_fn is None:
        engine, model_info = load_local_rapidocr(model_info)

    backup_path: Optional[Path] = None
    backup_done = False

    report_rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    processed = 0
    seen_hashes_this_run: Dict[str, Dict[str, Any]] = {}
    seen_shas_all = set()
    if overlays_dir is not None:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    paths = list(image_paths)
    total = len(paths)
    for idx, img_path in enumerate(paths, 1):
        try:
            sha = sha256_file(img_path)
            prev = annotations.get(sha)

            # Preserve approved annotations always; skip existing unless reprocess_pending=True.
            if prev is not None:
                is_approved = bool(prev.get("approved")) or prev.get("status") == "approved"
                if is_approved or not reprocess_pending:
                    is_dup = sha in seen_shas_all
                    seen_shas_all.add(sha)
                    ov_path = ""
                    if overlays_dir is not None:
                        ov_file = overlays_dir / f"{img_path.stem}_{sha[:8]}.jpg"
                        if not ov_file.exists():
                            with Image.open(img_path) as im:
                                orig_pil = ImageOps.exif_transpose(im).convert("RGB").copy()
                            render_review_overlay(orig_pil, prev, ov_file)
                        ov_path = str(ov_file)
                    row = {
                        "image": str(img_path.resolve()),
                        "sha256": sha,
                        "width": prev.get("width"),
                        "height": prev.get("height"),
                        "proposed_bbox_xyxy": json.dumps(prev.get("bbox_xyxy")),
                        "proposed_rotation_degrees": prev.get("proposed_rotation_degrees", prev.get("rotation_degrees", 0)),
                        "confidence": prev.get("confidence", ""),
                        "status": prev.get("status", "approved" if is_approved else "pending"),
                        "failure_reason": prev.get("failure_reason", ""),
                        "ocr_text_clue": prev.get("ocr_text_clue", ""),
                        "meter_type": prev.get("meter_type", "unknown"),
                        "includes_fractional_wheel": prev.get("includes_fractional_wheel", False),
                        "reused_duplicate_hash": is_dup,
                        "skipped_existing": True,
                        "error": "",
                        "overlay_path": ov_path,
                        "elapsed_ms": 0.0,
                    }
                    report_rows.append(row)
                    if progress_cb:
                        progress_cb(idx, total, row)
                    continue

            # Duplicate-hash reuse within batch run without re-running OCR
            if sha in seen_hashes_this_run:
                rec = dict(seen_hashes_this_run[sha])
                rec["image"] = str(img_path.resolve())
                rec["approved"] = False
                reused = True
                orig_pil = None
            else:
                with Image.open(img_path) as im:
                    orig_pil = ImageOps.exif_transpose(im).convert("RGB").copy()
                rec = propose_display_box(
                    orig_pil,
                    preferred_angle=0.0,
                    ocr_fn=ocr_fn,
                    engine=engine,
                    model_info=model_info,
                    image_path=img_path,
                    image_sha256=sha,
                )
                rec["approved"] = False
                seen_hashes_this_run[sha] = dict(rec)
                reused = False
            seen_shas_all.add(sha)

            if not backup_done and output_json.exists():
                backup_path = backup_annotation_file(output_json)
                backup_done = True

            # Never overwrite an approved record under any circumstance
            if prev and (prev.get("approved") or prev.get("status") == "approved"):
                continue
            annotations[sha] = rec
            atomic_write_json(output_json, {"version": existing_data.get("version", 1), "annotations": annotations})

            ov_path = ""
            if overlays_dir is not None:
                if orig_pil is None:
                    with Image.open(img_path) as im:
                        orig_pil = ImageOps.exif_transpose(im).convert("RGB").copy()
                ov_file = overlays_dir / f"{img_path.stem}_{sha[:8]}.jpg"
                render_review_overlay(orig_pil, rec, ov_file)
                ov_path = str(ov_file)

            row = {
                "image": str(img_path.resolve()),
                "sha256": sha,
                "width": rec["width"],
                "height": rec["height"],
                "proposed_bbox_xyxy": json.dumps(rec["bbox_xyxy"]),
                "proposed_rotation_degrees": rec["proposed_rotation_degrees"],
                "confidence": rec["confidence"],
                "status": rec["status"],
                "failure_reason": rec["failure_reason"],
                "ocr_text_clue": rec["ocr_text_clue"],
                "meter_type": rec["meter_type"],
                "includes_fractional_wheel": rec["includes_fractional_wheel"],
                "reused_duplicate_hash": reused,
                "skipped_existing": False,
                "error": "",
                "overlay_path": ov_path,
                "elapsed_ms": rec["elapsed_ms"],
            }
            report_rows.append(row)
            processed += 1
            if progress_cb:
                progress_cb(idx, total, row)
            if limit and processed >= limit:
                break
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            errors.append({"image": str(img_path.resolve()), "error": err_msg})
            row = {
                "image": str(img_path.resolve()),
                "sha256": "",
                "width": "",
                "height": "",
                "proposed_bbox_xyxy": "null",
                "proposed_rotation_degrees": 0,
                "confidence": 0.0,
                "status": "error",
                "failure_reason": "exception",
                "ocr_text_clue": "",
                "meter_type": "unknown",
                "includes_fractional_wheel": False,
                "reused_duplicate_hash": False,
                "skipped_existing": False,
                "error": err_msg,
                "overlay_path": "",
                "elapsed_ms": 0.0,
            }
            report_rows.append(row)
            if progress_cb:
                progress_cb(idx, total, row)

    rdir = report_dir or output_json.parent
    rdir.mkdir(parents=True, exist_ok=True)
    csv_path = rdir / f"{output_json.stem}_proposal_report.csv"
    json_path = rdir / f"{output_json.stem}_proposal_report.json"

    fieldnames = [
        "image", "sha256", "width", "height", "proposed_bbox_xyxy",
        "proposed_rotation_degrees", "confidence", "status", "failure_reason",
        "ocr_text_clue", "meter_type", "includes_fractional_wheel",
        "reused_duplicate_hash", "skipped_existing", "error", "overlay_path", "elapsed_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(report_rows)

    summary = {
        "ocr_model": model_info or {},
        "total_images_seen": len(report_rows),
        "newly_processed": processed,
        "skipped_existing": sum(1 for r in report_rows if r["skipped_existing"]),
        "duplicate_reused": sum(1 for r in report_rows if r["reused_duplicate_hash"]),
        "pending_proposed": sum(1 for r in report_rows if r["status"] == "pending"),
        "needs_manual_box": sum(1 for r in report_rows if r["status"] == "needs_manual_box"),
        "approved_preserved": sum(1 for r in report_rows if r["status"] == "approved"),
        "errors_count": len(errors),
        "errors": errors,
        "backup_file": str(backup_path) if backup_path else "",
        "annotation_file": str(output_json.resolve()),
        "csv_report": str(csv_path.resolve()),
        "json_report": str(json_path.resolve()),
        "overlays_dir": str(overlays_dir.resolve()) if overlays_dir is not None else "",
        "results": report_rows,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
