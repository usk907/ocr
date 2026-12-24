
import re
import logging
import threading

import cv2
import fitz
import numpy as np
from bill_parser import extract_bill_data
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    UploadFile,
    Depends
)
from rapidocr import RapidOCR
from server_config import verify_api_key

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Bill OCR"], dependencies=[Depends(verify_api_key)])

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PDF_PAGES = 20
MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_TYPES = {"text", "written", "auto"}

# Initialize once, at application startup.
ocr_engine = RapidOCR()

# Protect a shared OCR engine during concurrent requests.
ocr_lock = threading.Lock()

def evaluate_bill_result(confidence, data, validation):
    if confidence is None:
        confidence_level = "unavailable"
    elif confidence >= 0.90:
        confidence_level = "high"
    elif confidence >= 0.75:
        confidence_level = "medium"
    else:
        confidence_level = "low"

    required_fields = [
        "vendor_name",
        "invoice_number",
        "invoice_date",
        "total_amount"
    ]

    fields_present = all(
        data.get(field) is not None
        and str(data.get(field)).strip() != ""
        for field in required_fields
    )

    items_present = bool(data.get("items"))

    financial_validation_passed = (
        validation.get("total_matches") is True
        and not validation.get("item_mismatches")
    )

    satisfied = (
        confidence_level == "high"
        and fields_present
        and items_present
        and financial_validation_passed
    )

    return confidence_level, satisfied

def infer_bill_type(pages, requested):
    """Conservative classification: do not label an image as handwriting by guesswork.

    Native selectable PDF text proves it is digital text, but a scanned printed
    bill and a handwritten bill cannot be reliably distinguished by RapidOCR
    confidence alone. A 'written' override reflects caller input, not automatic
    detection, and therefore remains an explicit user-supplied classification.
    """
    if requested == "written":
        return "Handwritten", "user_supplied"
    if pages and all(p.get("processing_method") == "embedded_text" for p in pages):
        return "Digital", "embedded_text"
    if requested == "text":
        return "Digital", "user_supplied"
    raw_text = "\n".join(str(p.get("raw_text", "")) for p in pages)
    # An explicitly electronic ticket is digital even if saved as a screenshot PDF.
    if re.search(r"(?i)\b(?:e[- ]ticket|electronic\s+ticket|online\s+booking|e[- ]invoice)\b", raw_text):
        return "Digital", "document_evidence"
    return "Unknown", "not_classifiable"


def document_confidence(pages, data, validation):
    """Confidence tier for extracted bill data, not a calibrated probability.

    Unlike OCR-engine scores, embedded-PDF confidence uses evidence completeness
    and arithmetic consistency. Avoid returning 'unavailable' for readable PDF.
    """
    ocr_scores = [float(line["confidence"]) for p in pages
                  for line in p.get("ocr_lines", [])
                  if isinstance(line.get("confidence"), (int, float))]
    ocr_quality = sum(ocr_scores) / len(ocr_scores) if ocr_scores else None
    fields = ["vendor_name", "invoice_number", "invoice_date", "total_amount"]
    present = sum(bool(data.get(key)) or (key == "total_amount" and data.get(key) == 0)
                  for key in fields)
    items = data.get("items") or []
    travel = bool(re.search(r"(?i)\b(?:from city|to city|date of journey|passenger details|e-ticket)\b",
                            "\n".join(str(p.get("raw_text", "")) for p in pages)))
    if travel:
        confirmed = sum(bool(data.get(k)) for k in (
            "vendor_name", "invoice_number", "invoice_date", "total_amount", "fromToLocation"))
        if confirmed >= 4 and (ocr_quality is None or ocr_quality >= 0.55):
            return "medium", ocr_quality  # A fare isn't financially reconcilable without line items.
        return "low", ocr_quality
    matches = validation.get("total_matches") is True and not validation.get("item_mismatches")
    # Conflicting monetary values must never receive medium/high confidence.
    if validation.get("total_matches") is False:
        return "low", ocr_quality
    native = any(p.get("processing_method") == "embedded_text" for p in pages)
    if matches and len(items) >= 1 and present >= 3 and (ocr_quality is None or ocr_quality >= .80):
        return "high", ocr_quality
    if present >= 2 and (items or data.get("total_amount") is not None) and (ocr_quality is None or ocr_quality >= .65):
        return "medium", ocr_quality
    # Even with very legible text, poor field detection is low-confidence extraction.
    return "low", ocr_quality


def normalize_bill_type(bill_type):
    value = (bill_type or "auto").strip().lower()

    if value not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="bill_type must be text, written or auto"
        )

    return value


def run_ocr(image):
    with ocr_lock:
        result = ocr_engine(image)

    texts = list(result.txts or [])
    scores = list(result.scores or [])
    boxes = result.boxes

    lines = []

    for index, value in enumerate(texts):
        confidence = (
            float(scores[index])
            if index < len(scores)
            else None
        )

        box = None

        if boxes is not None and index < len(boxes):
            value_box = boxes[index]
            box = (
                value_box.tolist()
                if hasattr(value_box, "tolist")
                else list(value_box)
            )

        lines.append({
            "text": str(value),
            "confidence": confidence,
            "box": box
        })

    valid_scores = [
        line["confidence"]
        for line in lines
        if line["confidence"] is not None
    ]

    avg_confidence = (
        round(sum(valid_scores) / len(valid_scores), 4)
        if valid_scores else None
    )

    return {
        "text": "\n".join(texts),
        "lines": lines,
        "confidence": avg_confidence
    }


def decode_image(content):
    image = cv2.imdecode(
        np.frombuffer(content, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Cannot decode image"
        )

    height, width = image.shape[:2]

    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed limit"
        )

    return image


def check_bill_image_quality(image):
    height, width = image.shape[:2]
    warnings = []

    if width < 800 or height < 1000:
        warnings.append(
            f"Low-resolution bill image ({width}x{height}). "
            "OCR accuracy may be poor. Upload an original image or PDF."
        )

    return warnings


def _ocr_score(result):
    """Choose plausible orientation, not merely the highest OCR confidence."""
    lines = result.get("lines") or []
    readable = [line for line in lines if len(line.get("text", "").strip()) > 1]
    chars = sum(min(60, len(line["text"].strip())) for line in readable)
    numeric = sum(bool(re.search(r"\d", line["text"])) for line in readable)
    confidence = result.get("confidence") or 0
    return chars + numeric * 3 + confidence * min(40, len(readable))


def _run_document_ocr(image):
    """Printed text OCR with a guarded orientation fallback.

    RapidOCR is not a handwriting-specific model. Heavy recognition and angle
    search are avoided unless first-pass OCR appears implausibly sparse.
    """
    variants = [image]
    first = run_ocr(image)
    best = first
    best_score = _ocr_score(first)
    h, w = image.shape[:2]
    # Portrait/landscape mix, upside-down scans and phone images.
    if best_score < 80:
        variants = [
            cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(image, cv2.ROTATE_180),
            cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        ]
        for rotated in variants:
            candidate = run_ocr(rotated)
            candidate_score = _ocr_score(candidate)
            if candidate_score > best_score * 1.15:
                best, best_score = candidate, candidate_score
    return best


def _htr_bill_mode():
    """Read HTR bill mode dynamically so env overrides in tests/runtime apply cleanly."""
    import os
    enabled = os.getenv("HTR_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    if not enabled:
        return "off"
    mode = os.getenv("HTR_BILL_MODE", "off").strip().lower()
    return mode if mode in ("off", "shadow", "experimental") else "off"


def _maybe_run_bill_htr_shadow(image, lines, bill_type, page_number=1):
    if _htr_bill_mode() != "shadow":
        return
    try:
        import os
        from htr_inference import run_bill_htr_shadow
        run_bill_htr_shadow(
            image,
            lines,
            bill_type=bill_type,
            page_number=page_number,
            log_path=os.getenv("HTR_SHADOW_LOG_PATH", "").strip() or None,
        )
    except Exception as exc:
        logger.warning("Bill HTR shadow skipped: %s", type(exc).__name__)


def _run_document_ocr_with_frame(image):
    """Same guarded orientation search as _run_document_ocr, also returning selected frame."""
    first = run_ocr(image)
    best, best_frame = first, image
    best_score = _ocr_score(first)
    if best_score < 80:
        for rotated in (
            cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(image, cv2.ROTATE_180),
            cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ):
            candidate = run_ocr(rotated)
            candidate_score = _ocr_score(candidate)
            if candidate_score > best_score * 1.15:
                best, best_frame, best_score = candidate, rotated, candidate_score
    return best, best_frame


def run_bill_htr_experimental(image, lines, *, bill_type="auto", recognizer=None):
    """Test-only experimental comparison helper (never invoked on default API routes)."""
    from htr_inference import run_bill_htr_shadow
    return run_bill_htr_shadow(
        image,
        lines,
        bill_type=bill_type,
        recognizer=recognizer,
    )


def process_image(content, bill_type="auto"):
    image = decode_image(content)
    quality_warnings = check_bill_image_quality(image)
    if _htr_bill_mode() == "shadow":
        result, chosen_frame = _run_document_ocr_with_frame(image)
        _maybe_run_bill_htr_shadow(chosen_frame, result["lines"], bill_type, page_number=1)
    else:
        result = _run_document_ocr(image)

    return [{
        "page_number": 1,
        "processing_method": "ocr",
        "raw_text": result["text"],
        "confidence": result["confidence"],
        "ocr_lines": result["lines"],
        "quality_warnings": quality_warnings
    }]


def process_pdf(content, bill_type):
    pages = []

    try:
        document = fitz.open(
            stream=content,
            filetype="pdf"
        )
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF"
        )

    with document:
        if document.needs_pass:
            raise HTTPException(
                status_code=400,
                detail="Password-protected PDFs are not supported"
            )

        if document.page_count > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=413,
                detail="PDF exceeds 20 pages"
            )

        for page_index in range(document.page_count):
            page = document[page_index]

            embedded_text = page.get_text(
                "text",
                sort=True
            ).strip()

            # Use embedded text when suitable.
            # Written mode forces OCR on rendered pages.
            use_embedded = (
                bill_type != "written"
                and len(embedded_text) >= 30
            )

            if use_embedded:
                # Preserve geometry for table parsing in text-based PDFs.
                positioned_lines = []
                blocks = page.get_text("dict", sort=True).get("blocks", [])
                for block in blocks:
                    if "lines" not in block:
                        continue
                    for pdf_line in block["lines"]:
                        for span in pdf_line.get("spans", []):
                            span_text = span.get("text", "").strip()
                            if not span_text:
                                continue
                            x0, y0, x1, y1 = span["bbox"]
                            positioned_lines.append({
                                "text": span_text,
                                "confidence": None,
                                "box": [[x0, y0], [x1, y0],
                                        [x1, y1], [x0, y1]]
                            })
                # Native PDF tables keep column boundaries / cell associations.
                # This is much more reliable than parsing PDF text order alone.
                pdf_tables = []
                try:
                    for table in page.find_tables().tables:
                        grid = table.extract()
                        if grid:
                            pdf_tables.append(grid)
                except Exception as ex:
                    logger.debug("PDF table detection unavailable: %s", type(ex).__name__)

                pages.append({
                    "page_number": page_index + 1,
                    "processing_method": "embedded_text",
                    "raw_text": embedded_text,
                    "confidence": None,
                    "ocr_lines": positioned_lines,
                    "pdf_tables": pdf_tables
                })
                continue

            # Render scanned PDF at approximately 180 DPI.
            render_matrix = fitz.Matrix(2.0, 2.0)
            render_bounds = (page.rect * render_matrix).irect
            if render_bounds.width * render_bounds.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="PDF page dimensions exceed limit"
                )

            pix = page.get_pixmap(
                matrix=render_matrix,
                colorspace=fitz.csRGB,
                alpha=False
            )

            if pix.width * pix.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="PDF page dimensions exceed limit"
                )

            image = np.frombuffer(
                pix.samples,
                dtype=np.uint8
            ).reshape(
                pix.height,
                pix.width,
                3
            )

            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

            if _htr_bill_mode() == "shadow":
                result, chosen_frame = _run_document_ocr_with_frame(image)
                _maybe_run_bill_htr_shadow(chosen_frame, result["lines"], bill_type, page_number=page_index + 1)
            else:
                result = _run_document_ocr(image)

            pages.append({
                "page_number": page_index + 1,
                "processing_method": "ocr",
                "raw_text": result["text"],
                "confidence": result["confidence"],
                "ocr_lines": result["lines"]
            })

    return pages


def find_field(lines, patterns):
    for pattern in patterns:
        for line in lines:
            match = re.search(
                pattern,
                line,
                re.IGNORECASE
            )
            if match:
                return match.group(1).strip()

    return None


def to_amount(value):
    if not value:
        return None

    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


AMOUNT = r"([0-9][0-9,]*(?:\.[0-9]{1,2})?)"
SEP = r"\s*[:=#-]?\s*(?:Rs\.?|INR|₹)?\s*"


def extract_bill_fields(raw_text):
    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
    ]

    invoice_number = find_field(lines, [
        r"(?:invoice|bill)\s*(?:no\.?|number|#)"
        r"\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]*)"
    ])

    invoice_date = find_field(lines, [
        r"(?:invoice|bill)?\s*date\s*[:=-]?\s*"
        r"(\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4})"
    ])

    gstin = find_field(lines, [
        r"\b(\d{2}[A-Z]{5}\d{4}[A-Z]"
        r"[A-Z0-9]Z[A-Z0-9])\b"
    ])

    subtotal = find_field(lines, [
        r"(?:sub\s*total|taxable\s*value)"
        + SEP + AMOUNT
    ])

    tax_amount = find_field(lines, [
        r"(?:total\s*tax|tax\s*amount|gst\s*amount)"
        + SEP + AMOUNT
    ])

    total_amount = find_field(lines, [
        r"(?:grand\s*total|net\s*payable|"
        r"amount\s*payable|total\s*amount)"
        + SEP + AMOUNT
    ])

    return {
        "vendor_name": lines[0] if lines else None,
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "gstin": gstin,
        "subtotal": to_amount(subtotal),
        "tax_amount": to_amount(tax_amount),
        "total_amount": to_amount(total_amount),
        "items": []
    }


def process_bill(content, file_type, bill_type):
    if file_type == "pdf":
        pages = process_pdf(content, bill_type)
    else:
        pages = process_image(content, bill_type=bill_type)

    raw_text = "\n".join(
        page["raw_text"]
        for page in pages
        if page["raw_text"]
    )

    data, validation = extract_bill_data(pages)

    # Digital PDFs have no OCR-engine character scores. Derive a useful
    # extraction confidence tier from field evidence and numerical validation.
    confidence_level, confidence = document_confidence(pages, data, validation)
    _, satisfied = evaluate_bill_result(
        0.95 if confidence_level == "high" else
        0.80 if confidence_level == "medium" else 0.30,
        data, validation
    )
    detected_type, detection_source = infer_bill_type(pages, bill_type)
    if validation.get("total_matches") is False:
        satisfied = False
    data["billType"] = detected_type
    # fromToLocation is included by bill_parser in data, which the existing
    # Java controller forwards without requiring any Java code changes.
    data.setdefault("fromToLocation", None)

    warnings = [
        warning
        for page in pages
        for warning in page.get("quality_warnings", [])
    ]

    if bill_type == "written":
        warnings.append(
            "Handwriting-specific OCR is not yet enabled."
        )

    if detected_type == "Unknown":
        warnings.append("Bill type could not be reliably classified as handwritten or digital from OCR alone.")
    if detection_source == "user_supplied":
        warnings.append("Bill type comes from the caller selection, not automatic handwriting detection.")

    if not raw_text.strip():
        warnings.append("No text was extracted.")

    if not data.get("items") and not re.search(
            r"(?i)\b(?:date of journey|passenger details|from city|e-ticket)\b", raw_text):
        warnings.append(
            "No line items extracted. "
            "The bill may use an unsupported table layout."
        )

    return {
        "success": True,
        "file_type": file_type,
        "bill_type_requested": bill_type,
        "bill_type_detected": detected_type,
        "bill_type_detection_source": detection_source,
        "total_pages": len(pages),
        "confidenceLevel": confidence_level,
        "satisfied": satisfied,
        "data": data,
        "validation": validation,
        "confidence": confidence,
        "raw_text": raw_text,
        "pages": pages,
        "warnings": warnings
    }


@router.post("/bill-ocr")
def analyze_bill(
    file: UploadFile = File(...),
    bill_type: str = Form("auto")
):
    bill_type = normalize_bill_type(bill_type)

    try:
        content = file.file.read(MAX_FILE_SIZE + 1)

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty file"
            )

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Maximum file size is 10 MB"
            )

        # Check actual file signatures instead of trusting
        # filenames or uploaded Content-Type.
        if content.startswith(b"%PDF-"):
            file_type = "pdf"
        else:
            image = cv2.imdecode(
                np.frombuffer(content, dtype=np.uint8),
                cv2.IMREAD_UNCHANGED
            )

            if image is None:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported file. Use JPG, PNG, WEBP or PDF"
                )

            if content.startswith(b"\xff\xd8\xff"):
                file_type = "jpg"
            elif content.startswith(b"\x89PNG\r\n\x1a\n"):
                file_type = "png"
            elif (
                content.startswith(b"RIFF")
                and content[8:12] == b"WEBP"
            ):
                file_type = "webp"
            else:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format"
                )

        return process_bill(
            content,
            file_type,
            bill_type
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Bill OCR processing failed")
        raise HTTPException(
            status_code=500,
            detail="Bill OCR processing failed"
        )

    finally:
        file.file.close()


import requests
from urllib.parse import urlsplit
from pydantic import BaseModel, HttpUrl


class BillUrlRequest(BaseModel):
    billUrl: HttpUrl
    billType: str = "auto"


def download_bill_from_s3(url):
    parsed = urlsplit(url)

    bucket = "onthegostorage"
    allowed_hosts = {
        bucket + ".s3.ap-south-1.amazonaws.com",
        bucket + ".s3.amazonaws.com",
    }
    # Some Java S3 SDK configurations sign path-style URLs.
    path_style_hosts = {
        "s3.ap-south-1.amazonaws.com",
        "s3.amazonaws.com",
    }
    host = parsed.hostname
    host_allowed = host in allowed_hosts or (
        host in path_style_hosts
        and parsed.path.startswith("/" + bucket + "/")
    )

    if (
        parsed.scheme != "https"
        or not host_allowed
        or parsed.port is not None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise HTTPException(status_code=400, detail="Unapproved bill URL")

    try:
        with requests.get(
            url,
            stream=True,
            timeout=(10, 60),
            allow_redirects=False
        ) as response:

            if response.status_code != 200:
                raise HTTPException(
                    status_code=502,
                    detail="Unable to download bill from S3"
                )

            chunks = []
            total_size = 0

            for chunk in response.iter_content(
                chunk_size=65536
            ):
                if not chunk:
                    continue

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Bill exceeds 10 MB"
                    )

                chunks.append(chunk)

            return b"".join(chunks)

    except requests.RequestException as ex:
        logger.error("Bill S3 download failed: %s", ex)

        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve bill"
        )


def detect_bill_file_type(content):
    if content.startswith(b"%PDF-"):
        return "pdf"

    if content.startswith(b"\xff\xd8\xff"):
        return "jpg"

    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"

    if (
        content.startswith(b"RIFF")
        and content[8:12] == b"WEBP"
    ):
        return "webp"

    raise HTTPException(
        status_code=415,
        detail="Unsupported bill file format"
    )


@router.post("/bill-ocr-url")
def analyze_bill_from_url(request: BillUrlRequest):

    bill_type = normalize_bill_type(
        request.billType
    )

    content = download_bill_from_s3(
        str(request.billUrl)
    )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Empty bill file"
        )

    file_type = detect_bill_file_type(content)

    # Reuse existing OCR and bill extraction.
    result = process_bill(
        content,
        file_type,
        bill_type
    )

    return result

