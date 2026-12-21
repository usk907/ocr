import os
import re
import time
import urllib.request
from urllib.parse import urlsplit
import uvicorn
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from rapidocr import RapidOCR
from starlette.concurrency import run_in_threadpool

from analysis.detector import DisplayDetector
from analysis.engine import AnalyzerRegistry, RapidOCRAdapter
from analysis.pipeline import DashboardAnalyzer
from analysis.validation import format_response
from parsers.odometer import confidence_level, parse_odometer
from analog_deskew import deskew_and_read_analog, rotate_bound
from server_config import OCR_HOST, OCR_PORT, verify_api_key


app = FastAPI(title="TrackerPal OCR Service")

ocr_engine = RapidOCR()

PARSERS: Dict[str, Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = {
    "odometer": parse_odometer,
}

HINT_RE = re.compile(r"([AO0]D[O0]|TR[I1L]P|KM|MPH|TOTAL)\b", re.IGNORECASE)
_DAY_GAMMA_LUT = np.array([((i / 255.0) ** 1.6) * 255 for i in range(256)], dtype=np.uint8)
_NIGHT_GAMMA_LUT = np.array([((i / 255.0) ** 0.58) * 255 for i in range(256)], dtype=np.uint8)


def fetch_image_from_url(url: str, timeout: int = 15) -> bytes:
    try:
        parsed = urlsplit(url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Image URL must be an absolute HTTP or HTTPS URL")
        req = urllib.request.Request(
            url.strip(), headers={"User-Agent": "TrackerPal-OCR/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise HTTPException(status_code=400, detail=f"Image URL returned HTTP {resp.status}")
            data = resp.read(20 * 1024 * 1024 + 1)
            if len(data) > 20 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Image exceeds 20 MiB")
            return data
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch image_url: {exc}")


def decode_and_resize(image_bytes: bytes, max_width: int = 960) -> np.ndarray:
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


def run_ocr(img: np.ndarray) -> List[Dict[str, Any]]:
    result = ocr_engine(img, use_cls=False)
    if not result.txts:
        return []

    detections = []
    for box, txt, score in zip(result.boxes, result.txts, result.scores):
        detections.append({
            "text": txt,
            "confidence": round(float(score), 3),
            "box": box.tolist(),
        })
    return detections


def _is_upright(detections: List[Dict[str, Any]]) -> int:
    horiz = 0
    vert = 0
    for d in detections:
        if len(d["text"].strip()) < 2:
            continue
        xs = [pt[0] for pt in d["box"]]
        ys = [pt[1] for pt in d["box"]]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if h > w * 1.25:
            vert += 1
        elif w >= h:
            horiz += 1
    return 1 if horiz > vert else 0


def _pass_rank(
    detections: List[Dict[str, Any]], extracted: Dict[str, Any]
) -> Tuple[int, int, int, int, float, int]:
    odo = extracted.get("odometer")
    has_odo = 1 if (isinstance(odo, dict) and odo.get("value") is not None) else 0
    upright = _is_upright(detections)
    not_clipped = 0 if extracted.get("_clipped") else 1
    odo_val = odo.get("value") if has_odo else None
    odo_digits = len(str(int(odo_val))) if isinstance(odo_val, (int, float)) else 0
    has_4plus_digits = 1 if odo_digits >= 4 else 0
    odo_conf = float(odo.get("confidence") or 0.0) if has_odo else 0.0
    cue_hits = sum(1 for d in detections if HINT_RE.search(d["text"]))
    return (has_odo, upright, not_clipped, has_4plus_digits, odo_conf, cue_hits)


def _is_confident_match(rank: Tuple[int, int, int, int, float, int]) -> bool:
    has_odo, upright, not_clipped, has_4plus_digits, odo_conf, _ = rank
    return (
        has_odo == 1
        and upright == 1
        and not_clipped == 1
        and has_4plus_digits == 1
        and odo_conf >= 0.90
    )


def _call_parser(
    parser: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]],
    detections: List[Dict[str, Any]],
    upright_height: Optional[int] = None,
    image: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if not parser:
        return {"texts": [d["text"] for d in detections]}
    if parser is parse_odometer:
        return parse_odometer(detections, image_height=upright_height, image=image)
    return parser(detections)


def run_best_pass(
    img: np.ndarray,
    parser: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]],
    lighting: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    det_0 = run_ocr(img)
    ext_0 = _call_parser(parser, det_0, upright_height=img.shape[0], image=img)
    best_det, best_ext, best_variant = det_0, ext_0, "original"
    best_img = img

    if not parser:
        return best_det, best_ext, best_variant

    best_rank = _pass_rank(det_0, ext_0)
    if _is_confident_match(best_rank):
        return best_det, best_ext, best_variant

    orientations = [
        ("rotated_90_cw", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)),
        ("rotated_90_ccw", cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]
    for label, variant_img in orientations:
        det = run_ocr(variant_img)
        ext = _call_parser(parser, det, image=variant_img)
        rank = _pass_rank(det, ext)
        if rank > best_rank:
            best_det, best_ext, best_variant, best_rank = det, ext, label, rank
            best_img = variant_img
        if _is_confident_match(best_rank):
            return best_det, best_ext, best_variant

    enh_suffix = "night_lift" if lighting == "night" else "day_glare"
    enh_img = enhance_adaptive(best_img, lighting)
    det_enh = run_ocr(enh_img)
    ext_enh = _call_parser(
        parser,
        det_enh,
        upright_height=enh_img.shape[0] if best_variant == "original" else None,
        image=best_img,
    )
    rank_enh = _pass_rank(det_enh, ext_enh)
    if rank_enh > best_rank:
        best_det, best_ext, best_variant, best_rank = (
            det_enh,
            ext_enh,
            f"{best_variant}_{enh_suffix}",
            rank_enh,
        )
    if _is_confident_match(best_rank):
        return best_det, best_ext, best_variant

    # Straighten & read analog dial crop using un-enhanced upscaled crop for visual decimal verification
    h, w = best_img.shape[:2]
    dial_crop = best_img[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]

    det_analog, ext_analog, applied_angle = deskew_and_read_analog(
        dial_crop,
        run_ocr,
        parser,
    )
    if parser is parse_odometer and det_analog:
        raw_analog = cv2.resize(
            rotate_bound(dial_crop, applied_angle),
            None,
            fx=1.75,
            fy=1.75,
            interpolation=cv2.INTER_CUBIC,
        )
        ext_analog = _call_parser(parser, det_analog, image=raw_analog)
    rank_analog = _pass_rank(det_analog, ext_analog)
    if rank_analog > best_rank:
        best_det, best_ext, best_variant, best_rank = (
            det_analog,
            ext_analog,
            f"{best_variant}_analog_deskew_{applied_angle:g}deg",
            rank_analog,
        )

    return best_det, best_ext, best_variant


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


async def _parse_json_image_request(request: Request) -> Tuple[str, Dict[str, Any]]:
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Malformed JSON request body")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON request body must be an object")

    raw_url = payload.get("url")
    if raw_url is None:
        raw_url = payload.get("image_url")
    if raw_url is None:
        raw_url = payload.get("imageUrl")

    if not isinstance(raw_url, str) or not raw_url.strip():
        raise HTTPException(status_code=400, detail="Missing or empty 'url' in JSON request body")

    return raw_url.strip(), payload


async def resolve_image_or_url(
    request: Optional[Request],
    file: Optional[UploadFile],
    url: Optional[str],
    image_url: Optional[str],
    max_bytes: Optional[int] = None,
) -> Tuple[bytes, Dict[str, str], Dict[str, Any]]:
    """Resolve image bytes and source metadata from JSON url, form file, or form url."""
    content_type = (request.headers.get("content-type") or "").lower() if request is not None else ""
    if "application/json" in content_type:
        resolved_url, payload = await _parse_json_image_request(request)
        image_bytes = await run_in_threadpool(fetch_image_from_url, resolved_url)
        if max_bytes is not None and len(image_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail="Image exceeds 20 MiB")
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty image data")
        return image_bytes, {"imageUrl": resolved_url}, payload

    has_file = file is not None and bool(file.filename)
    form_url = url if (url is not None and url.strip()) else image_url
    has_url = form_url is not None and bool(form_url.strip())

    if has_file and has_url:
        raise HTTPException(status_code=400, detail="Provide either an image file or a URL, not both")
    if not has_file and not has_url:
        raise HTTPException(status_code=400, detail="Provide either 'file' or 'url'")

    if has_file:
        image_bytes = await file.read(max_bytes + 1) if max_bytes is not None else await file.read()
        if max_bytes is not None and len(image_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail="Image exceeds 20 MiB")
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty image data")
        return image_bytes, {"image": file.filename}, {}

    resolved_url = form_url.strip()
    image_bytes = await run_in_threadpool(fetch_image_from_url, resolved_url)
    if max_bytes is not None and len(image_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MiB")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image data")
    return image_bytes, {"imageUrl": resolved_url}, {}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": "RapidOCR + Adaptive Day/Night OpenCV",
        "supportedDocTypes": list(PARSERS.keys()),
    }


@app.post("/analyze", dependencies=[Depends(verify_api_key)])
async def analyze_image(
    request: Request = None,
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    image_url: Optional[str] = Form(None),
    doc_type: str = Form("odometer"),
):
    start = time.perf_counter()

    image_bytes, source_info, json_payload = await resolve_image_or_url(
        request, file, url, image_url, max_bytes=20 * 1024 * 1024
    )
    if json_payload and json_payload.get("doc_type"):
        doc_type = str(json_payload["doc_type"])

    try:
        img = decode_and_resize(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    lighting = detect_lighting(img)
    parser = PARSERS.get(doc_type.lower())
    detections, extracted, pass_used = run_best_pass(img, parser, lighting)
    is_clipped = bool(extracted.pop("_clipped", False))
    _normalize_extracted_fields(extracted)
    status_info = _build_extraction_status(doc_type, extracted, is_clipped)
    for item in extracted.values():
        if isinstance(item, dict) and item.get("value") is not None:
            item.setdefault("requiresReview", item.get("level") != "high")

    candidate_params = [
        dict(item, field=field)
        for field, item in extracted.items()
        if field in _TARGET_FIELDS and isinstance(item, dict) and item.get("value") is not None
    ]

    if status_info["redoRequired"] and doc_type.lower() == "odometer":
        for field in _TARGET_FIELDS:
            if field in extracted:
                extracted[field] = None

    response: Dict[str, Any] = {
        "extractedData": extracted,
        "status": status_info["status"],
        "redoRequired": status_info["redoRequired"],
        "message": status_info["message"],
    }
    response.update(source_info)
    response["candidateParameters"] = candidate_params
    response["docType"] = doc_type
    response["lighting"] = lighting
    response["passUsed"] = pass_used
    response["processingTimeSec"] = round(time.perf_counter() - start, 3)
    response["allDetectedData"] = [
        {
            "text": d["text"],
            "confidence": d["confidence"],
            "level": confidence_level(d["confidence"]),
        }
        for d in detections
    ]
    return response


registry = AnalyzerRegistry()
# Optional detector; absence or incompatible OpenCV build must not disable OCR.
_detector = None
_model = Path(os.environ.get('OCR_DISPLAY_MODEL', str(Path(__file__).resolve().parent / 'runs/odo_detector/weights/best.onnx')))
if _model.is_file() and os.environ.get('OCR_DISABLE_DETECTOR') != '1':
    try:
        _detector = DisplayDetector(_model)
    except Exception as exc:
        print(f'Display detector unavailable: {exc}')
registry.register('dashboard', DashboardAnalyzer(RapidOCRAdapter(run_ocr), enhance_adaptive, _detector))


@app.post("/v2/analyze", dependencies=[Depends(verify_api_key)])
async def analyze_v2(
    request: Request = None,
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    image_url: Optional[str] = Form(None),
    analysis_type: str = Form("dashboard"),
):
    data, source_info, json_payload = await resolve_image_or_url(
        request, file, url, image_url, max_bytes=20 * 1024 * 1024
    )
    if "analysis_type" in json_payload:
        analysis_type = json_payload["analysis_type"]
    if not isinstance(analysis_type, str) or not analysis_type.strip():
        raise HTTPException(status_code=422, detail="analysis_type must be a non-empty string")
    try:
        analyzer = registry.get(analysis_type)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    def process():
        try:
            image = decode_and_resize(data, max_width=4096)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if image.shape[0] * image.shape[1] > 24_000_000:
            raise HTTPException(status_code=413, detail='Decoded image exceeds pixel limit')
        return analyzer.analyze(image)
    result = await run_in_threadpool(process)
    result.update(source_info)
    return format_response(result)


if __name__ == "__main__":
    uvicorn.run("main:app", host=OCR_HOST, port=OCR_PORT, reload=False)
