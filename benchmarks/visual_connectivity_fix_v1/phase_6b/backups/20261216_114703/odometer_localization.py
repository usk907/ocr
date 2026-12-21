
"""Locate potential odometer regions for visual verification."""

import cv2
import numpy as np
import re


def normalize_digit_box(box):
    points = np.asarray(box, dtype=np.float32)

    if points.shape != (4, 2):
        return None

    tl, tr, br, bl = points

    width = (
        np.linalg.norm(tr - tl)
        + np.linalg.norm(br - bl)
    ) / 2

    height = (
        np.linalg.norm(bl - tl)
        + np.linalg.norm(br - tr)
    ) / 2

    if min(width, height) < 5:
        return None

    if height > width:
        points = points[[1, 2, 3, 0]]

    return points


def rectify_window(
    image,
    box,
    left_pad=0.0,
    right_pad=0.0,
    vertical_pad=0.10,
):
    points = normalize_digit_box(box)

    if points is None:
        return None

    tl, tr, br, bl = points

    top = tr - tl
    bottom = br - bl

    tl = tl - top * left_pad
    bl = bl - bottom * left_pad

    tr = tr + top * right_pad
    br = br + bottom * right_pad

    left = bl - tl
    right = br - tr

    tl = tl - left * vertical_pad
    tr = tr - right * vertical_pad

    bl = bl + left * vertical_pad
    br = br + right * vertical_pad

    width = (
        np.linalg.norm(tr - tl)
        + np.linalg.norm(br - bl)
    ) / 2

    height = (
        np.linalg.norm(bl - tl)
        + np.linalg.norm(br - tr)
    ) / 2

    if height < 5:
        return None

    ratio = width / height

    if not 1.2 <= ratio <= 12:
        return None

    src = np.array(
        [tl, tr, br, bl],
        dtype=np.float32,
    )

    h, w = image.shape[:2]

    if (
        np.any(src[:, 0] < 0)
        or np.any(src[:, 0] >= w)
        or np.any(src[:, 1] < 0)
        or np.any(src[:, 1] >= h)
    ):
        return None

    out_h = 96
    out_w = int(out_h * ratio)

    dst = np.array(
        [
            [0, 0],
            [out_w - 1, 0],
            [out_w - 1, out_h - 1],
            [0, out_h - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(src, dst)

    return cv2.warpPerspective(
        image,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
    )


def locate_odometer_windows(
    image,
    detections,
    max_windows=12,
):
    """Generate bounded proposals from numeric OCR detections."""

    proposals = []

    if image is None or not detections:
        return proposals

    candidates = []

    for detection in detections:

        text = str(
            detection.get("text", "")
        ).strip()

        confidence = float(
            detection.get("confidence", 0)
        )

        if confidence < 0.80:
            continue

        if not re.fullmatch(
            r"\d{3,7}(?:\.\d)?",
            text,
        ):
            continue

        # Exclude common speedometer markings.
        if text.isdigit() and int(text) <= 200:
            continue

        box = detection.get("box", [])

        if normalize_digit_box(box) is None:
            continue

        candidates.append(
            (text, confidence, box)
        )

    candidates.sort(
        key=lambda c: (
            len(c[0].replace(".", "")),
            c[1],
        ),
        reverse=True,
    )

    for text, confidence, box in candidates:

        digits = len(text.replace(".", ""))

        if digits <= 4:
            padding_options = [
                (0.0, 0.0),
                (0.0, 0.50),
                (0.0, 1.00),
                (0.50, 0.50),
                (1.00, 0.0),
            ]
        else:
            padding_options = [
                (0.0, 0.0),
                (0.10, 0.10),
                (0.0, 0.20),
            ]

        for left, right in padding_options:

            crop = rectify_window(
                image,
                box,
                left_pad=left,
                right_pad=right,
            )

            if crop is None:
                continue

            proposals.append(
                {
                    "image": crop,
                    "sourceText": text,
                    "ocrConfidence": confidence,
                    "sourceBox": box,
                    "leftPadding": left,
                    "rightPadding": right,
                }
            )

            print(
                "[OCR-LOCALIZATION] "
                f"text={text} "
                f"left={left} "
                f"right={right} "
                f"shape={crop.shape}",
                flush=True,
            )

            if len(proposals) >= max_windows:
                return proposals

    return proposals
