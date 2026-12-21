
"""Locate potential odometer regions for visual verification."""

import cv2
import numpy as np
import re
from analysis.diagnostics import diagnostic_print as print


def transform_points(points, matrix):
    """Map Nx2 pixel coordinates through a 2x3 affine or 3x3 homography."""
    pts = np.asarray(points, dtype=np.float64)
    mat = np.asarray(matrix, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
        raise ValueError("points must be a finite Nx2 array")
    if mat.shape == (2, 3):
        return cv2.transform(pts[None].astype(np.float64), mat)[0]
    if mat.shape != (3, 3) or not np.isfinite(mat).all():
        raise ValueError("matrix must be finite 2x3 affine or 3x3 homography")
    homogeneous = np.c_[pts, np.ones(len(pts))] @ mat.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-12):
        raise ValueError("point maps to infinity")
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def inverse_transform_points(points, matrix):
    """Map points back where the supplied transform is invertible."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape == (2, 3):
        mat = np.vstack([mat, [0.0, 0.0, 1.0]])
    if mat.shape != (3, 3) or abs(np.linalg.det(mat)) < 1e-12:
        raise ValueError("transformation is not invertible")
    return transform_points(points, np.linalg.inv(mat))


def rotation_matrix(width, height, orientation):
    """Pixel-coordinate homography matching cv2 ROTATE_* operations."""
    if orientation == 0:
        return np.eye(3), (width, height)
    if orientation == 1:  # clockwise
        return np.array([[0, -1, height - 1], [1, 0, 0], [0, 0, 1]], float), (height, width)
    if orientation == 2:  # counterclockwise
        return np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]], float), (height, width)
    if orientation == 3:  # 180
        return np.array([[-1, 0, width - 1], [0, -1, height - 1], [0, 0, 1]], float), (width, height)
    raise ValueError("orientation must be 0, 1, 2, or 3")


def normalize_digit_box(box):
    try:
        points = np.asarray(box, dtype=np.float32)
    except (TypeError, ValueError):
        return None

    if points.shape != (4, 2) or not np.isfinite(points).all():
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

    # A detected text quad extending beyond the source suggests a clipped digit row.
    if np.any(src[:, 0] < 0) or np.any(src[:, 0] > w - 1) or np.any(src[:, 1] < 0) or np.any(src[:, 1] > h - 1):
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

    crop = cv2.warpPerspective(
        image,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
    )
    return crop


def locate_odometer_windows(
    image,
    detections,
    max_windows=12,
    provenance=None,
):
    """Generate bounded proposals from numeric OCR detections."""

    proposals = []

    if image is None or not detections:
        return proposals

    # A declared crop-local frame is valid only when caller supplied its image.
    # Provenance is advisory here; no coordinate conversion is guessed.
    if provenance is not None and not provenance.get("available", True):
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

            points = normalize_digit_box(box)
            rectification = None
            if points is not None:
                tl, tr, br, bl = points
                src = np.array([tl, tr, br, bl], np.float32)
                hh, ww = crop.shape[:2]
                dst = np.array([[0, 0], [ww-1, 0], [ww-1, hh-1], [0, hh-1]], np.float32)
                rectification = cv2.getPerspectiveTransform(src, dst).tolist()

            proposals.append(
                {
                    "image": crop,
                    "sourceText": text,
                    "ocrConfidence": confidence,
                    "sourceBox": box,
                    "leftPadding": left,
                    "rightPadding": right,
                    "coordinateSpace": (provenance or {}).get("coordinate_space", "image_local"),
                    "sourceDimensions": {"height": int(image.shape[0]), "width": int(image.shape[1])},
                    "rectificationMatrix": rectification,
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
