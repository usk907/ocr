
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

def normalize_adaptive_digit(glyph):
    """Use isotropic scaling and retain thin disconnected components."""
    normalized = normalize_digit(glyph)
    if normalized is None:
        return None
    h, w = glyph.shape
    scale = min(26 / w, 42 / h)
    if scale >= 1:
        return normalized
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    y, x = (48 - nh) // 2, (32 - nw) // 2
    target = normalized[y:y+nh, x:x+nw]
    n, labels = cv2.connectedComponents(glyph)
    for idx in range(1, n):
        component = np.uint8(labels == idx)
        resized = cv2.resize(component, (nw, nh), interpolation=cv2.INTER_NEAREST)
        if not np.any(resized):
            support = cv2.resize(component.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
            target[support >= max(.25, support.max() * .70)] = 255
            if support.max() > 0 and not np.any(target[support > 0]):
                target.flat[int(support.argmax())] = 255
    return normalized


def extract_adaptive_glyph(cell, polarity=None):
    """Measure a cell before normalization, retaining disconnected strokes."""
    if cell is None or cell.size == 0 or min(cell.shape[:2]) < 4:
        return None
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
    if max(gray.shape) > 160:
        scale = 160 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    _, light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Corners are less likely than the middle of an edge to intersect a digit.
    rim = np.concatenate((light[:2, :2].ravel(), light[:2, -2:].ravel(),
                          light[-2:, :2].ravel(), light[-2:, -2:].ravel()))
    if polarity is None:
        light_share = np.count_nonzero(light) / light.size
        polarity = ("light" if light_share < .43 else "dark" if light_share > .57
                    else "dark" if np.mean(rim) >= 127.5 else "light")
    binary = cv2.bitwise_not(light) if polarity == "dark" else light
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    valid = np.zeros(n, dtype=bool)
    for i, (x, y, gw, gh, area) in enumerate(stats[1:], 1):
        if area < max(2, 0.004 * h * w):
            continue
        if area > 0.70 * h * w or (gw >= 0.94 * w and gh <= 0.16 * h):
            continue
        if gh < 0.15 * h and gw < 0.24 * w:
            continue
        valid[i] = True
    mask = valid[labels].astype(np.uint8) * 255
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, gw, gh = cv2.boundingRect(points)
    if gw < 2 or gh < max(4, 0.25 * h):
        return None
    glyph = mask[y:y + gh, x:x + gw]
    # The same isotropic normalization is used for reference and observed glyphs.
    normalized = normalize_adaptive_digit(glyph)
    if normalized is None:
        return None
    dist = cv2.distanceTransform(np.pad(glyph, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    stroke = 2 * np.percentile(dist[glyph != 0], 85) / gh
    fg, bg = float(np.median(gray[mask != 0])), float(np.median(gray[mask == 0]))
    components = []
    for bx, by, bw, bh, _ in stats[valid]:
        # Store components in glyph-relative coordinates.
        components.append(((bx - x) / gw, (by - y) / gh, bw / gw, bh / gh))
    # Contrast probes at seven possible segment centers, in raw intensity
    # space. Only consumers with positive segment structure use them.
    segment_probes = {}
    for name, sx, sy in (("a", .5, .10), ("g", .5, .50), ("d", .5, .90),
                         ("f", .14, .30), ("b", .86, .30), ("e", .14, .70), ("c", .86, .70)):
        cx, cy = round(x + sx * (gw - 1)), round(y + sy * (gh - 1))
        roi = gray[max(0, cy-1):cy+2, max(0, cx-1):cx+2]
        segment_probes[name] = abs(float(np.median(roi)) - bg)
    return {"mask": normalized, "binary": mask, "polarity": polarity,
            "bounds": (x / w, y / h, gw / w, gh / h),
            "aspect": gw / gh, "stroke": float(stroke), "contrast": abs(fg - bg),
            "foreground": fg, "background": bg, "components": components,
            "segmentProbes": segment_probes}

