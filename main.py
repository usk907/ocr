import os
import ipaddress
import socket
import time
import urllib.request
from functools import lru_cache
from urllib.parse import urlsplit
import uvicorn
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from analysis.model_runtime import create_rapidocr
from analysis.acceptance import acceptance_fields
from analysis.detector import DisplayDetector
from analysis.engine import AnalyzerRegistry, RapidOCRAdapter
from analysis.pipeline import DashboardAnalyzer
from analysis.validation import format_response
from analysis.diagnostics import diagnostic_print as print
from parsers.odometer import confidence_level, parse_odometer
from analysis.reliability import read_dashboard
from analysis.service_runtime import BoundedWorker, RequestSizeLimit, check_image_header, request_deadline
from server_config import (OCR_ALLOWED_IMAGE_HOSTS, OCR_FETCH_MAX_PENDING, OCR_HOST,
                           OCR_MAX_IMAGE_PIXELS, OCR_MAX_PENDING, OCR_NATIVE_SOURCE_MAX_PIXELS, OCR_PORT,
                           OCR_REQUEST_TIMEOUT_SEC, verify_api_key)

app = FastAPI(title="TrackerPal OCR Service")
app.add_middleware(RequestSizeLimit)

# Saved-results browser reviewer is opt-in and serves no inference endpoints.
if os.getenv("ENABLE_V5_REVIEW") == "1":
    from review.v5_reviewer import router as v5_review_router
    app.include_router(v5_review_router)

from bill_ocr import router as bill_ocr_router

app.include_router(bill_ocr_router)

ocr_engine = create_rapidocr()
dashboard_worker = BoundedWorker(OCR_MAX_PENDING, serialized=True)
fetch_worker = BoundedWorker(OCR_FETCH_MAX_PENDING)

PARSERS: Dict[str, Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = {
    "odometer": parse_odometer,
}

_DAY_GAMMA_LUT = np.array([((i / 255.0) ** 1.6) * 255 for i in range(256)], dtype=np.uint8)
_NIGHT_GAMMA_LUT = np.array([((i / 255.0) ** 0.58) * 255 for i in range(256)], dtype=np.uint8)


class _RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPException(status_code=400, detail='Image URL redirects are disabled')


_image_url_opener = urllib.request.build_opener(_RejectRedirect())


def _validate_image_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname or
            parsed.username is not None or parsed.password is not None or parsed.fragment):
        raise HTTPException(status_code=400, detail='Invalid image URL')
    if parsed.port not in (None, 80 if parsed.scheme == 'http' else 443):
        raise HTTPException(status_code=400, detail='Unapproved image URL port')
    host = parsed.hostname.lower().rstrip('.')
    if OCR_ALLOWED_IMAGE_HOSTS and host not in OCR_ALLOWED_IMAGE_HOSTS:
        raise HTTPException(status_code=400, detail='Unapproved image URL host')
    addresses = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == 'https' else 80),
                                   type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(record[4][0]).is_global for record in addresses):
        raise HTTPException(status_code=400, detail='Image URL must resolve to a public address')


def fetch_image_from_url(url: str, timeout: int = 15) -> bytes:
    try:
        _validate_image_url(url.strip())
        req = urllib.request.Request(
            url.strip(), headers={"User-Agent": "TrackerPal-OCR/1.0"},
        )
        with _image_url_opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise HTTPException(status_code=400, detail=f"Image URL returned HTTP {resp.status}")
            data = resp.read(20 * 1024 * 1024 + 1)
            if len(data) > 20 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Image exceeds 20 MiB")
            return data
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail='Failed to fetch image URL') from exc


def decode_and_resize(image_bytes: bytes, max_width: int = 960, source=None) -> np.ndarray:
    if not image_bytes:
        raise ValueError("Empty image data")
    check_image_header(image_bytes)
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("Invalid or unsupported image content") from exc
    if img is None:
        raise ValueError("Invalid or unsupported image content")

    h, w = img.shape[:2]
    if h * w > OCR_MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail='Decoded image exceeds pixel limit')
    scale = min(1.0, max_width / float(w), (max_width * 2) / float(h))
    if source is not None and scale < 1.0 and h * w <= OCR_NATIVE_SOURCE_MAX_PIXELS:
        source.append(img)
    if scale < 1.0:
        scaled_width = max_width if scale == max_width / float(w) else max(1, int(w * scale))
        img = cv2.resize(img, (scaled_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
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


def run_best_pass(
    img: np.ndarray,
    parser: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]],
    lighting: str,
    source=None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    if parser is parse_odometer:
        return read_dashboard(img, run_ocr, enhance_adaptive, lighting, ocr_engine.recognize_txt, source)
    detections = run_ocr(img)
    return detections, parser(detections) if parser else {"texts": [d["text"] for d in detections]}, "original"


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
    deadline: Optional[float] = None,
) -> Tuple[bytes, Dict[str, str], Dict[str, Any]]:
    """Resolve image bytes and source metadata from JSON url, form file, or form url."""
    deadline = deadline if deadline is not None else time.monotonic() + OCR_REQUEST_TIMEOUT_SEC
    content_type = (request.headers.get("content-type") or "").lower() if request is not None else ""
    if "application/json" in content_type:
        resolved_url, payload = await _parse_json_image_request(request)
        image_bytes = await fetch_worker.run(lambda: fetch_image_from_url(resolved_url), deadline)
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
    image_bytes = await fetch_worker.run(lambda: fetch_image_from_url(resolved_url), deadline)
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
        "dashboardDetectorAvailable": _detector is not None,
        "dashboardModelsLoaded": {
            "textDetection": ocr_engine.text_det is not None,
            "textRecognition": ocr_engine.text_rec is not None,
        },
        "modelConfiguration": {
            "displayFormat": _detector.output_format if _detector is not None else None,
            "opencvThreads": cv2.getNumThreads(),
            "onnxIntraThreads": ocr_engine.cfg.EngineConfig.onnxruntime.intra_op_num_threads,
            "onnxInterThreads": ocr_engine.cfg.EngineConfig.onnxruntime.inter_op_num_threads,
        },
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
    deadline = request_deadline(request)

    image_bytes, source_info, json_payload = await resolve_image_or_url(
        request, file, url, image_url, max_bytes=20 * 1024 * 1024, deadline=deadline
    )
    if json_payload and json_payload.get("doc_type"):
        doc_type = str(json_payload["doc_type"])

    return await dashboard_worker.run(
        lambda: _process_legacy(image_bytes, source_info, doc_type, start, deadline), deadline
    )


def _process_legacy(image_bytes, source_info, doc_type, start, deadline):
    try:
        originals = []
        img = decode_and_resize(image_bytes, source=originals)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    lighting = detect_lighting(img)
    parser = PARSERS.get(doc_type.lower())
    if (parser is parse_odometer and (
            (os.getenv("OCR_VISUAL_SHADOW") == "1" and os.getenv("OCR_VISUAL_ADAPTIVE") == "1")
            or os.getenv("OCR_EXPERIMENTAL_RANKING") == "1")):
        import hashlib
        from analysis.adaptive_reconstruction import SOURCE_HASH

        token = SOURCE_HASH.set(hashlib.sha256(image_bytes).hexdigest())
        try:
            detections, extracted, pass_used = run_best_pass(img, parser, lighting, next(iter(originals), None))
        finally:
            SOURCE_HASH.reset(token)
    else:
        detections, extracted, pass_used = run_best_pass(img, parser, lighting, next(iter(originals), None))

    if parser is parse_odometer and (
        os.getenv("OCR_ADDITIONAL_RECOVERY", "0") == "1"
        or os.getenv("OCR_ADDITIONAL_RECOVERY_SHADOW", "0") == "1"
    ):
        from analysis.additional_recovery import run_additional_recovery
        detections, extracted, pass_used = run_additional_recovery(
            img,
            detections,
            extracted,
            pass_used,
            lighting,
            run_ocr,
            ocr_engine.recognize_txt,
        )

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
    odometer_status = acceptance_fields(extracted.get('odometer'),
                                       redo=status_info['redoRequired'], clipped=is_clipped)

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
    response.update(odometer_status)
    if parser is parse_odometer and os.getenv('OCR_HYBRID_SHADOW') == '1':
        response['hybridShadow'] = _collect_hybrid_shadow(next(iter(originals), img), deadline)
    if parser is parse_odometer and _htr_odometer_mode() == 'shadow':
        _maybe_run_odometer_htr_shadow(next(iter(originals), img), img, detections, extracted)
    return response


def _htr_odometer_mode() -> str:
    enabled = os.getenv('HTR_ENABLED', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
    if not enabled:
        return 'off'
    mode = os.getenv('HTR_ODOMETER_MODE', 'off').strip().lower()
    return mode if mode in ('off', 'shadow', 'experimental') else 'off'


def _maybe_run_odometer_htr_shadow(source_image, work_image, detections, extracted) -> None:
    """Log-only HTRNet shadow comparison on suitable non-analog display crops."""
    try:
        from analysis.dashboard import dial_context
        from htr_inference import crop_quad_line, run_odometer_htr_shadow

        dash_type = 'analog_dial_possible' if dial_context(detections) else 'unknown'
        crop = None
        if dash_type == 'unknown' and _detector is not None:
            regions = _detector.detect(source_image)
            if regions:
                bx, by, bw, bh = regions[0]['box']
                h, w = source_image.shape[:2]
                pad_x, pad_y = round(bw * 0.12), round(bh * 0.18)
                x1, y1 = max(0, bx - pad_x), max(0, by - pad_y)
                x2, y2 = min(w, bx + bw + pad_x), min(h, by + bh + pad_y)
                if x2 > x1 and y2 > y1:
                    crop = source_image[y1:y2, x1:x2]
        if dash_type == 'unknown' and crop is None:
            evidence = {}
            parse_odometer(detections, image=work_image, evidence=evidence)
            pick_box = (evidence.get('pick') or {}).get('box')
            if pick_box:
                crop = crop_quad_line(work_image, pick_box)
        odo = extracted.get('odometer') if isinstance(extracted, dict) else None
        run_odometer_htr_shadow(
            crop,
            existing_reading=odo.get('value') if isinstance(odo, dict) else None,
            existing_text=str(odo.get('rawText') or '') if isinstance(odo, dict) else '',
            existing_confidence=odo.get('confidence') if isinstance(odo, dict) else None,
            dashboard_type=dash_type,
            log_path=os.getenv('HTR_SHADOW_LOG_PATH', '').strip() or None,
        )
    except Exception as exc:
        print(f'HTR odometer shadow skipped: {type(exc).__name__}')


def run_odometer_htr_experimental(crop, *, existing_reading=None, dashboard_type='unknown', recognizer=None):
    """Test-only experimental comparison helper (never invoked on default API routes)."""
    from htr_inference import run_odometer_htr_shadow
    return run_odometer_htr_shadow(
        crop,
        existing_reading=existing_reading,
        dashboard_type=dashboard_type,
        recognizer=recognizer,
    )


registry = AnalyzerRegistry()
# Optional detector; absence or incompatible OpenCV build must not disable OCR.
_detector = None
_model = Path(os.environ.get('OCR_DISPLAY_MODEL', str(Path(__file__).resolve().parent / 'runs/odo_detector/weights/best.onnx')))
if _model.is_file() and os.environ.get('OCR_DISABLE_DETECTOR') != '1':
    try:
        _detector = DisplayDetector(
            _model, threshold=float(os.getenv('OCR_DISPLAY_THRESHOLD', '0.35')),
            output_format=os.getenv('OCR_DISPLAY_OUTPUT_FORMAT', 'raw_xywh'),
            class_ids=tuple(int(item) for item in os.getenv('OCR_DISPLAY_CLASS_IDS', '0').split(',')),
            input_size=int(os.getenv('OCR_DISPLAY_INPUT_SIZE', '640')),
            nms_threshold=float(os.getenv('OCR_DISPLAY_NMS', '0.45')),
            limit=int(os.getenv('OCR_DISPLAY_TOP_K', '3')),
        )
    except Exception as exc:
        print(f'Display detector unavailable: {exc}')
registry.register('dashboard', DashboardAnalyzer(RapidOCRAdapter(run_ocr), enhance_adaptive, _detector))


@lru_cache(maxsize=1)
def _openocr_recognizer():
    from analysis.recognition import OpenOCRRecognizer
    base = Path(__file__).resolve().parent / 'experiments/specialized_ocr'
    return OpenOCRRecognizer(os.getenv('OCR_OPENOCR_MODEL', str(base / 'openocr_rec_model.onnx')),
                             os.getenv('OCR_OPENOCR_DICTIONARY', str(base / 'openocr_dict.txt')))


def _collect_hybrid_shadow(image, deadline):
    from analysis.hybrid_shadow import collect_hybrid_proposals
    remaining = deadline - time.monotonic()
    if _detector is None or remaining < 1:
        return {'candidates': [], 'errors': ['detector_or_budget_unavailable']}
    recognizer_error = None
    try:
        recognizer = _openocr_recognizer()
    except Exception as exc:
        recognizer = None
        recognizer_error = type(exc).__name__
    result = collect_hybrid_proposals(image, _detector, run_ocr, ocr_engine.recognize_txt, recognizer,
                                      budget=max(0, min(5.0, deadline - time.monotonic())))
    if recognizer_error:
        result['errors'].append(recognizer_error)
    return result


@lru_cache(maxsize=1)
def _v5_ensemble():
    """Load the experimental saved V5 ensemble lazily for its opt-in API."""
    from analysis.v3_pipeline import V3Config, V3Pipeline
    from analysis.v5_ensemble import V5Ensemble

    root = Path(__file__).resolve().parent
    config = V3Config(
        detector_path=Path(os.getenv('V5_DISPLAY_MODEL', str(root / 'models/odometer_round3_best.pt'))),
        digit_model_path=Path(os.getenv('V5_DIGIT_MODEL', str(root / 'models/weights.pt'))),
        detector_confidence=float(os.getenv('V5_DETECTOR_CONFIDENCE', '0.15')),
        digit_confidence=float(os.getenv('V5_DIGIT_CONFIDENCE', '0.25')),
        image_size=int(os.getenv('V5_IMAGE_SIZE', '640')),
        device=os.getenv('V5_DEVICE', 'cpu'),
    )
    v3 = V3Pipeline.load(config, recognizer=ocr_engine.recognize_txt)

    def run_v2(image):
        analyzer = registry.get('dashboard')
        return format_response(analyzer.analyze(image))

    return V5Ensemble(v3, run_v2,
                      detector_weak_threshold=float(os.getenv('V5_WEAK_DETECTOR_THRESHOLD', '0.35')))


if os.getenv('ENABLE_V5_API') == '1':
    @app.post("/v5/analyze", dependencies=[Depends(verify_api_key)])
    async def analyze_v5(
        request: Request = None,
        file: Optional[UploadFile] = File(None),
        url: Optional[str] = Form(None),
        image_url: Optional[str] = Form(None),
        analysis_type: str = Form("dashboard"),
    ):
        deadline = request_deadline(request)
        data, source_info, json_payload = await resolve_image_or_url(
            request, file, url, image_url, max_bytes=20 * 1024 * 1024, deadline=deadline
        )
        if "analysis_type" in json_payload:
            analysis_type = json_payload["analysis_type"]
        if not isinstance(analysis_type, str) or analysis_type.strip().lower() not in ("dashboard", "odometer"):
            raise HTTPException(status_code=422, detail="V5 supports dashboard/odometer analysis only")

        def process_v5():
            try:
                image = decode_and_resize(data, max_width=4096)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if image.shape[0] * image.shape[1] > 24_000_000:
                raise HTTPException(status_code=413, detail='Decoded image exceeds pixel limit')
            try:
                return _v5_ensemble().analyze(image)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=f'V5 model file unavailable: {exc}') from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=f'V5 runtime unavailable: {exc}') from exc

        result = await dashboard_worker.run(process_v5, deadline)
        result.update(source_info)
        return result


@app.post("/v2/analyze", dependencies=[Depends(verify_api_key)])
async def analyze_v2(
    request: Request = None,
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    image_url: Optional[str] = Form(None),
    analysis_type: str = Form("dashboard"),
):
    deadline = request_deadline(request)
    data, source_info, json_payload = await resolve_image_or_url(
        request, file, url, image_url, max_bytes=20 * 1024 * 1024, deadline=deadline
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
            originals = []
            image = decode_and_resize(data, max_width=4096, source=originals)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if image.shape[0] * image.shape[1] > 24_000_000:
            raise HTTPException(status_code=413, detail='Decoded image exceeds pixel limit')
        result = analyzer.analyze(image)
        if os.getenv('OCR_HYBRID_SHADOW') == '1':
            result['hybridShadow'] = _collect_hybrid_shadow(next(iter(originals), image), deadline)
        return result
    result = await dashboard_worker.run(process, deadline)
    result.update(source_info)
    return format_response(result)


if __name__ == "__main__":
    uvicorn.run("main:app", host=OCR_HOST, port=OCR_PORT, reload=False)
