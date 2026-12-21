
"""Segment odometer windows into individual digit cells."""

import cv2
import numpy as np
from analysis.diagnostics import diagnostic_print as print


def normalize_gray(image):
    """Convert image to normalized grayscale."""

    if image is None or image.size == 0:
        return None

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(4, 4),
    )

    return clahe.apply(gray)


def create_binary_variants(gray):
    """Support both dark and light digit polarity."""

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    return [
        binary,
        cv2.bitwise_not(binary),
    ]


def normalize_digit(image, width=32, height=48):
    """Normalize digit shape while preserving aspect ratio."""

    points = cv2.findNonZero(image)

    if points is None:
        return None

    x, y, w, h = cv2.boundingRect(points)

    if w < 2 or h < 3:
        return None

    digit = image[y:y + h, x:x + w]

    scale = min(
        (width - 6) / w,
        (height - 6) / h,
    )

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(
        digit,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST,
    )

    canvas = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    offset_x = (width - new_w) // 2
    offset_y = (height - new_h) // 2

    canvas[
        offset_y:offset_y + new_h,
        offset_x:offset_x + new_w,
    ] = resized

    return canvas


def find_digit_boundaries(gray, digit_count):
    """Estimate cell boundaries using vertical edge evidence."""

    height, width = gray.shape[:2]

    if not 3 <= digit_count <= 7:
        return None

    pitch = width / float(digit_count)

    if pitch < 5:
        return None

    gradient = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    projection = np.mean(
        np.abs(gradient),
        axis=0,
    )

    projection = np.convolve(
        projection,
        np.ones(3) / 3,
        mode="same",
    )

    boundaries = [0]

    for index in range(1, digit_count):

        expected = int(round(index * pitch))
        radius = max(1, int(pitch * 0.15))

        start = max(
            boundaries[-1] + int(pitch * 0.60),
            expected - radius,
        )

        end = min(
            width - 1,
            expected + radius + 1,
        )

        if start >= end:
            boundary = expected
        else:
            boundary = start + int(
                np.argmin(projection[start:end])
            )

        boundaries.append(boundary)

    boundaries.append(width)

    widths = np.diff(boundaries)

    if np.any(widths < pitch * 0.55):
        return None

    if np.any(widths > pitch * 1.45):
        return None

    return boundaries


def analyze_digit_cell(cell):
    """Extract possible digit shapes from one cell."""

    gray = normalize_gray(cell)

    if gray is None:
        return []

    height, width = gray.shape[:2]

    candidates = []

    for binary in create_binary_variants(gray):

        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8,
            )
        )

        cleaned = np.zeros_like(binary)

        for index in range(1, count):

            x, y, w, h, area = stats[index]

            if area < max(3, width * height * 0.005):
                continue

            if area > width * height * 0.75:
                continue

            # Preserve horizontal and vertical digital segments.
            is_horizontal_segment = (
                w >= width * 0.18
                and w >= h * 1.5
                and h >= 2
            )

            is_vertical_segment = (
                h >= height * 0.12
                and h >= w * 1.5
                and w >= 2
            )

            if (
                h < height * 0.08
                and not is_horizontal_segment
                and not is_vertical_segment
            ):
                continue

            cleaned[labels == index] = 255

        foreground_ratio = (
            np.count_nonzero(cleaned)
            / float(cleaned.size)
        )

        if not 0.03 <= foreground_ratio <= 0.65:
            continue

        points = cv2.findNonZero(cleaned)

        if points is None:
            continue

        _, _, glyph_w, glyph_h = (
            cv2.boundingRect(points)
        )

        if glyph_h < height * 0.25:
            continue

        if glyph_w < 2:
            continue

        normalized = normalize_digit(cleaned)

        if normalized is None:
            continue

        candidates.append(
            {
                "image": normalized,
                "foregroundRatio": round(
                    foreground_ratio, 4
                ),
            }
        )

    return candidates


def segment_digits(image, digit_count):
    """Return ordered digit cells and shape candidates."""

    gray = normalize_gray(image)

    if gray is None:
        return None

    boundaries = find_digit_boundaries(
        gray,
        digit_count,
    )

    if boundaries is None:
        return None

    cells = []

    for index in range(digit_count):

        x1 = boundaries[index]
        x2 = boundaries[index + 1]

        cell = image[:, x1:x2].copy()

        if cell.size == 0:
            return None

        candidates = analyze_digit_cell(cell)

        cells.append(
            {
                "index": index,
                "x1": x1,
                "x2": x2,
                "original": cell,
                "candidates": candidates,
                "valid": bool(candidates),
            }
        )

    valid_count = sum(
        cell["valid"] for cell in cells
    )

    coverage = valid_count / float(digit_count)

    print(
        "[OCR-SEGMENTATION] "
        f"digits={digit_count} "
        f"boundaries={boundaries} "
        f"valid={valid_count}/{digit_count} "
        f"coverage={coverage:.3f}",
        flush=True,
    )

    return {
        "digitCount": digit_count,
        "boundaries": boundaries,
        "cells": cells,
        "validCount": valid_count,
        "coverage": round(coverage, 4),
        "complete": valid_count == digit_count,
    }
