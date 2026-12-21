import re
import cv2
import numpy as np
from analysis.diagnostics import diagnostic_print as print

# ============================================================
# Configuration
# ============================================================

MIN_DETECTION_CONFIDENCE = 0.80
MIN_RECOGNITION_CONFIDENCE = 0.85
MIN_AGREEMENT = 2
MAX_FINAL_CONFIDENCE = 0.89


# ============================================================
# Detect cropped numeric display
# ============================================================


def detect_cropped_display(image, detections):
    if image is None or not detections:
        return None

    h, w = image.shape[:2]
    candidates = []

    for detection in detections:
        raw = str(detection.get("text", "")).strip()
        confidence = float(detection.get("confidence", 0))

        if confidence < MIN_DETECTION_CONFIDENCE:
            continue

        if not re.fullmatch(r"\d[\d.\s]{2,9}", raw):
            continue

        points = np.asarray(
            detection.get("box", []),
            dtype=np.float32,
        )

        if points.shape != (4, 2):
            continue

        tl, tr, br, bl = points

        width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2

        height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2

        if height < 15:
            continue

        angle = abs(
            np.degrees(
                np.arctan2(
                    tr[1] - tl[1],
                    tr[0] - tl[0],
                )
            )
        )

        if angle > 15:
            continue

        if width / w < 0.55:
            continue

        if height / h < 0.15:
            continue

        if not 1.8 <= width / height <= 12:
            continue

        candidates.append(detection)

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda d: d["confidence"],
    )


# ============================================================
# Perspective correction
# ============================================================


def crop_region(image, box, left=0.0, right=0.0, return_transform=False):
    points = np.asarray(box, dtype=np.float32)

    if points.shape != (4, 2):
        return None

    tl, tr, br, bl = points

    top = tr - tl
    bottom = br - bl

    tl = tl - top * left
    bl = bl - bottom * left

    tr = tr + top * right
    br = br + bottom * right

    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2

    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2

    if width < 15 or height < 15:
        return None

    h, w = image.shape[:2]

    src = np.array(
        [tl, tr, br, bl],
        dtype=np.float32,
    )

    if (
        np.any(src[:, 0] < -2)
        or np.any(src[:, 0] > w + 2)
        or np.any(src[:, 1] < -2)
        or np.any(src[:, 1] > h + 2)
    ):
        return None

    out_h = 96

    out_w = max(
        16,
        min(
            1200,
            round(out_h * width / height),
        ),
    )

    dst = np.array(
        [
            [0, 0],
            [out_w - 1, 0],
            [out_w - 1, out_h - 1],
            [0, out_h - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(
        src,
        dst,
    )

    cropped = cv2.warpPerspective(
        image,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if return_transform:
        return cropped, matrix, src.copy(), dst.copy()
    return cropped


# ============================================================
# Multiple OCR preprocessing variants
# ============================================================


def recognize_variants(crop, recognize):
    if crop is None or crop.size == 0:
        return []

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY,
    )

    enhanced = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(6, 2),
    ).apply(gray)

    binary = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )[1]

    variants = [
        crop,
        cv2.cvtColor(
            enhanced,
            cv2.COLOR_GRAY2BGR,
        ),
        cv2.cvtColor(
            binary,
            cv2.COLOR_GRAY2BGR,
        ),
    ]

    output = recognize(variants)

    if output is None:
        return []

    texts = getattr(output, "txts", None)
    scores = getattr(output, "scores", None)

    if texts is None or scores is None:
        return []

    readings = []

    for text, score in zip(texts, scores):
        readings.append(
            (
                str(text).strip(),
                float(score),
            )
        )

    return readings


# ============================================================
# Mechanical wheel appearance
# ============================================================


def classify_cropped_display(crop):
    """
    Estimate whether the display contains regularly
    spaced mechanical wheel boundaries.

    Absence of wheel evidence does not prove
    that the display is digital.
    """

    if crop is None or crop.size == 0:
        return "unknown"

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY,
    )

    h, w = gray.shape[:2]

    if h < 20 or w < 60:
        return "unknown"

    band = gray[
        int(h * 0.15) : int(h * 0.85),
        :,
    ]

    smooth = cv2.GaussianBlur(
        band,
        (3, 3),
        0,
    )

    gradient = cv2.Sobel(
        smooth,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    vertical_edges = np.mean(
        np.abs(gradient),
        axis=0,
    )

    threshold = max(
        float(
            np.percentile(
                vertical_edges,
                90,
            )
        ),
        15.0,
    )

    peaks = []

    for x in range(2, w - 2):
        if (
            vertical_edges[x] >= threshold
            and vertical_edges[x] >= vertical_edges[x - 1]
            and vertical_edges[x] >= vertical_edges[x + 1]
        ):
            if not peaks or x - peaks[-1] >= w * 0.06:
                peaks.append(x)

    if len(peaks) >= 4:
        gaps = np.diff(peaks)

        if len(gaps) >= 3:
            regularity = float(np.std(gaps)) / max(
                float(np.mean(gaps)),
                1.0,
            )

            if regularity < 0.30:
                return "mechanical_possible"

    return "unknown"


# ============================================================
# Numeric recognition agreement
# ============================================================


def agreed_numeric_reading(
    readings,
    mechanical_decimal=False,
):
    votes = {}

    for text, confidence in readings:
        text = str(text).strip()
        confidence = float(confidence)

        if confidence < MIN_RECOGNITION_CONFIDENCE:
            continue

        # Normalize grouped numeric text.
        if re.fullmatch(
            r"\d{1,3}\s+\d{3}",
            text,
        ):
            text = re.sub(r"\s+", "", text)

        if mechanical_decimal:

            # Remove a misplaced decimal only when
            # a separate tenths wheel is supported.
            if re.fullmatch(
                r"\d\.\d{3,5}",
                text,
            ):
                text = text.replace(".", "")

            if not re.fullmatch(
                r"\d{4,7}",
                text,
            ):
                continue

        else:

            # Preserve explicit decimal points.
            if not re.fullmatch(
                r"\d{3,7}(?:\.\d)?",
                text,
            ):
                continue

        votes.setdefault(
            text,
            [],
        ).append(confidence)

    agreed = [
        (text, scores) for text, scores in votes.items() if len(scores) >= MIN_AGREEMENT
    ]

    if len(agreed) != 1:
        return None

    text, scores = agreed[0]

    # Reject conflicting high-confidence readings.
    for alternative, alternative_scores in votes.items():
        if alternative != text and max(alternative_scores) >= 0.90:
            return None

    return {
        "text": text,
        "confidence": min(scores),
    }


# ============================================================
# Mechanical decimal-wheel recognition
# ============================================================


def extract_decimal_wheel(
    image,
    candidate,
    recognize,
):
    points = np.asarray(
        candidate.get("box", []),
        dtype=np.float32,
    )

    if points.shape != (4, 2):
        return None

    tl, tr, br, bl = points

    raw = re.sub(
        r"[.\s]",
        "",
        str(candidate.get("text", "")),
    )

    if not re.fullmatch(r"\d{4,6}", raw):
        return None

    pitch_top = (tr - tl) / len(raw)
    pitch_bottom = (br - bl) / len(raw)

    image_h, image_w = image.shape[:2]

    # Calculate the available space for the final wheel.
    available_top = (
        image_w - 1 - tr[0]
    ) / max(float(pitch_top[0]), 1.0)

    available_bottom = (
        image_w - 1 - br[0]
    ) / max(float(pitch_bottom[0]), 1.0)

    available_ratio = min(
        1.0,
        available_top,
        available_bottom,
    )

    print(
        f"[OCR-CROPPED-WHEEL-SPACE] "
        f"available_ratio={available_ratio:.3f}",
        flush=True,
    )

    # Reject severely incomplete wheel regions.
    if available_ratio < 0.60:
        return None

    wheel_box = np.array(
        [
            tr,
            tr + pitch_top * available_ratio,
            br + pitch_bottom * available_ratio,
            br,
        ],
        dtype=np.float32,
    )

    wheel_box[:, 0] = np.clip(
        wheel_box[:, 0],
        0,
        image_w - 1,
    )

    wheel_box[:, 1] = np.clip(
        wheel_box[:, 1],
        0,
        image_h - 1,
    )

    wheel = crop_region(
        image,
        wheel_box,
    )

    main = crop_region(
        image,
        candidate["box"],
    )
    print(
        f"[OCR-CROPPED-WHEEL-BOX] "
        f"box={wheel_box.tolist()} "
        f"wheel_shape="
        f"{None if wheel is None else wheel.shape}",
        flush=True,
    )

    if wheel is None or main is None:
        return None

    main_gray = cv2.cvtColor(
        main,
        cv2.COLOR_BGR2GRAY,
    )

    wheel_gray = cv2.cvtColor(
        wheel,
        cv2.COLOR_BGR2GRAY,
    )

    main_median = float(np.median(main_gray))

    wheel_median = float(np.median(wheel_gray))

    contrast = wheel_median - main_median

    print(
        f"[OCR-CROPPED-WHEEL] " f"contrast={contrast:.2f}",
        flush=True,
    )

    # Require a distinctly lighter final wheel.
    if contrast < 25:
        return None

    if wheel_gray.std() < 12:
        return None

    h, w = wheel.shape[:2]

    digit_crop = wheel[
        int(h * 0.10) : int(h * 0.80),
        :,
    ]

    readings = recognize_variants(
        digit_crop,
        recognize,
    )

    print(
        f"[OCR-CROPPED-DECIMAL] " f"readings={readings}",
        flush=True,
    )

    votes = {}

    for text, confidence in readings:
        if re.fullmatch(r"\d", text) and confidence >= MIN_RECOGNITION_CONFIDENCE:
            votes.setdefault(
                text,
                [],
            ).append(confidence)

    agreed = [
        (digit, scores)
        for digit, scores in votes.items()
        if len(scores) >= MIN_AGREEMENT
    ]

    if len(agreed) != 1:
        return None

    digit, scores = agreed[0]

    for alternative, alternative_scores in votes.items():
        if alternative != digit and max(alternative_scores) >= 0.90:
            return None

    return {
        "digit": int(digit),
        "confidence": min(scores),
    }


# ============================================================
# Check whether the detected strip touches image boundaries
# ============================================================


def touches_image_boundary(image, candidate):
    h, w = image.shape[:2]

    points = np.asarray(
        candidate.get("box", []),
        dtype=np.float32,
    )

    if points.shape != (4, 2):
        return True

    margin = max(
        2,
        min(h, w) * 0.005,
    )

    return bool(
        np.min(points[:, 0]) <= margin
        or np.max(points[:, 0]) >= w - margin
        or np.min(points[:, 1]) <= margin
        or np.max(points[:, 1]) >= h - margin
    )


# ============================================================
# Build compatible OCR response
# ============================================================


def build_cropped_result(
    value,
    confidence,
    meter_type,
    detections,
):
    confidence = float(confidence)

    final_confidence = round(
        min(
            confidence,
            MAX_FINAL_CONFIDENCE,
        ),
        3,
    )

    fields = {
        "odometer": {
            "value": value,
            "confidence": final_confidence,
            "level": "medium",
            "ocrConfidence": round(
                confidence,
                3,
            ),
            "requiresReview": True,
        }
    }

    print(
        f"[OCR-CROPPED-SUCCESS] "
        f"type={meter_type} "
        f"value={value} "
        f"confidence={confidence:.3f}",
        flush=True,
    )

    return (
        detections,
        fields,
        "cropped_odometer",
    )


# ============================================================
# Main cropped odometer recognition method
# ============================================================


def read_cropped_odometer(
    image,
    detections,
    recognize,
    diagnostics=None,
):
    """
    Handle cropped odometer images.

    Supported recovery paths:

    1. Integer readings.
    2. Explicit decimal readings.
    3. Mechanical readings with a separately
       recognized contrasting decimal wheel.
    4. Mechanical integer candidates, subject
       to completeness verification.

    Ambiguous readings return None so that the
    existing dashboard pipeline remains responsible.
    """

    candidate = detect_cropped_display(
        image,
        detections,
    )

    if candidate is None:
        return None

    print(
        f"[OCR-CROPPED] " f"candidate={candidate['text']}",
        flush=True,
    )

    crop_result = crop_region(
        image,
        candidate["box"],
        return_transform=diagnostics is not None,
    )

    if diagnostics is not None and crop_result is not None:
        main, crop_matrix, crop_src, crop_dst = crop_result
    else:
        main = crop_result

    if main is None:
        return None
    if diagnostics is not None:
        diagnostics.update(
            image=main,
            source_box=candidate.get("box"),
            coordinate_space="rectified_crop_local",
            image_dimensions={"height": int(main.shape[0]), "width": int(main.shape[1])},
            transformation={"type": "perspective", "matrix": crop_matrix.tolist(),
                            "inverse": cv2.invert(crop_matrix)[1].tolist(),
                            "source_quad": crop_src.tolist(), "destination_quad": crop_dst.tolist(),
                            "source_dimensions": {"height": int(image.shape[0]), "width": int(image.shape[1])}},
        )

    display_type = classify_cropped_display(main)

    readings = recognize_variants(
        main,
        recognize,
    )

    print(
        f"[OCR-CROPPED-MAIN] " f"type={display_type} " f"readings={readings}",
        flush=True,
    )

    decimal = extract_decimal_wheel(
        image,
        candidate,
        recognize,
    )

    # --------------------------------------------------------
    # CASE 1: Mechanical meter with decimal wheel
    # --------------------------------------------------------

    if decimal is not None:

        agreed = agreed_numeric_reading(
            readings,
            mechanical_decimal=True,
        )

        if agreed is None:
            return None

        text = agreed["text"]

        value = float(f"{text}.{decimal['digit']}")

        recognition_confidence = min(
            agreed["confidence"],
            decimal["confidence"],
        )

        return build_cropped_result(
            value,
            recognition_confidence,
            "mechanical_decimal",
            detections,
        )

    # --------------------------------------------------------
    # Recognize integer or explicit decimal
    # --------------------------------------------------------

    agreed = agreed_numeric_reading(
        readings,
        mechanical_decimal=False,
    )

    if agreed is None:
        return None

    text = agreed["text"]

    recognition_confidence = agreed["confidence"]

    # A boundary-touching OCR box may omit digits.
    if touches_image_boundary(
        image,
        candidate,
    ):
        print(
            "[OCR-CROPPED-REJECT] " "Numeric region touches image boundary",
            flush=True,
        )

        return None

    # --------------------------------------------------------
    # CASE 2: Digital-style explicit decimal reading
    # --------------------------------------------------------

    if "." in text:

        if display_type == "mechanical_possible":
            print(
                "[OCR-CROPPED-REJECT] " "Mechanical decimal placement uncertain",
                flush=True,
            )

            return None

        return build_cropped_result(
            float(text),
            recognition_confidence,
            "explicit_decimal",
            detections,
        )

    # --------------------------------------------------------
    # CASE 3: Mechanical meter without decimal
    # --------------------------------------------------------

    if display_type == "mechanical_possible":

        # Failure to detect a decimal wheel does not
        # establish that all wheels have been captured.
        # Defer until complete-wheel verification
        # is available.

        print(
            "[OCR-CROPPED-REJECT] "
            "Mechanical integer requires "
            "complete-wheel verification",
            flush=True,
        )

        return None

    # --------------------------------------------------------
    # CASE 4: Digital-style integer reading
    # --------------------------------------------------------

    if text.isdigit():

        return build_cropped_result(
            int(text),
            recognition_confidence,
            "integer_unclassified",
            detections,
        )

    return None
