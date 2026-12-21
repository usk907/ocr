"""Bounded adaptive reconstruction for shadow diagnostics."""
import hashlib
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from analysis.digit_segmentation import extract_adaptive_glyph, find_digit_boundaries, normalize_gray
from analysis.digit_templates import (DIGITS, SEVEN_SEGMENT_MAP, eligible_real_templates,
                                      load_real_templates, render_mechanical_digit, render_seven_segment_digit)
from analysis.display_reconstruction import (bend_digit, parse_candidate_reading,
                                              reconstruct_segment_digit, render_adaptive_sequence)
from analysis.visual_verification import MIN_DIGIT_MARGIN, MIN_DIGIT_SIMILARITY

SOURCE_HASH = ContextVar("adaptive_source_sha256", default=None)
MAX_ADAPTIVE_WINDOWS = 6
MAX_TEMPLATES_PER_DIGIT = 3
MAX_CROP_WIDTH = 420


def _layout(image, count):
    gray = normalize_gray(image)
    height, width = gray.shape
    gradient = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    activity = np.percentile(gradient, 70, axis=0)
    columns = np.flatnonzero(activity > max(20, np.percentile(activity, 75) * .42))
    spans = [(0, 0, width, height, 0.)]
    if len(columns) > width * .20:
        lo, hi = np.quantile(columns, (.025, .975))
        pad = width / count * .29
        spans.append((max(0, int(lo - pad)), 0, min(width, int(hi + pad + 1)), height, 0.))
    # A compact background component can supply physical panel bounds even when
    # the localized window includes bezel, labels or an opposite-polarity wheel.
    native = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    for polarity in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        _, binary = cv2.threshold(native, 0, 255, polarity | cv2.THRESH_OTSU)
        stride = int(np.clip(round(height * .065), 3, 9))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((stride, stride), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
        panels = []
        for x, y, w, h, area in stats[1:]:
            if (w >= width * .55 and h >= height * .27 and h <= height * .90
                    and count * .42 <= w / h <= count * 1.30 and area / (w * h) >= .56):
                panels.append((int(area), int(x), int(y), int(w), int(h)))
        if panels:
            _, x, y, w, h = max(panels)
            inset = round(h * .09)
            spans.append((x, y + inset, x + w, y + h - inset, .45))
    best, best_panel, best_quality = None, None, -np.inf
    for left, top, right, bottom, bonus in dict.fromkeys(spans):
        boundaries = find_digit_boundaries(gray[top:bottom, left:right], count)
        if boundaries is None:
            continue
        cells = [(left + a, left + b, extract_adaptive_glyph(image[top:bottom, left + a:left + b]))
                 for a, b in zip(boundaries, boundaries[1:])]
        shapes = [shape for _, _, shape in cells if shape is not None]
        if not shapes:
            continue
        heights = np.array([s["bounds"][3] for s in shapes])
        centers = np.array([s["bounds"][1] + s["bounds"][3] / 2 for s in shapes])
        clipping = sum(s["bounds"][0] < .015 or sum(s["bounds"][::2]) > .985 for s in shapes)
        quality = len(shapes) - 1.5 * np.std(heights) - np.std(centers) - .22 * clipping + bonus
        if quality > best_quality:
            best, best_panel, best_quality = cells, (left, top, right, bottom), quality
    return best, best_panel


def _segment_geometry(shape):
    """Require distinct axis-aligned segment-sized components in several slots."""
    xs, ys, widths, heights = np.asarray(shape["components"]).T
    horizontal = (widths > .38) & (heights < .24)
    vertical = (widths < .42) & (heights > .16) & (heights < .56)
    if np.count_nonzero(horizontal) < 2 or np.count_nonzero(vertical) < 2:
        return None
    cx, cy = xs + widths / 2, ys + heights / 2
    thickness = np.r_[heights[horizontal], widths[vertical] * shape["aspect"]]
    gap = max(.016, float(np.min(np.abs(cy[vertical, None] - cy[horizontal])
                                - heights[vertical, None] / 2
                                - heights[horizontal] / 2)))
    sides = []
    for side in (cx < .5, cx >= .5):
        use = vertical & side
        if np.count_nonzero(use) >= 2 and np.ptp(cy[use]) > .18:
            sides.append(np.polyfit(cy[use], cx[use], 1)[0] * shape["aspect"])
    return {"aspect": shape["aspect"], "horizontalLength": float(np.median(widths[horizontal])),
            "verticalLength": float(np.median(heights[vertical])),
            "thickness": float(np.median(thickness)), "gap": min(.09, gap),
            "slant": float(np.clip(np.median(sides), -.22, .22)) if sides else 0.0}


def characterize_display(cells, height):
    shapes = [shape for _, _, shape in cells if shape is not None]
    size = len(cells)
    if not shapes:
        return None
    structured = [(s, g) for s in shapes if (g := _segment_geometry(s)) is not None]
    geometry = [g for _, g in structured]
    geometry = ({key: float(np.median([item[key] for item in geometry])) for key in geometry[0]}
                if len(geometry) >= max(2, size // 2) else None)
    centers = np.array([(a + b) / 2 for a, b, s in cells if s is not None])
    bounds = np.asarray([s["bounds"] for s in shapes])
    mid = bounds[:, 1] + bounds[:, 3] / 2
    perspective, baseline_bend = None, None
    if len(shapes) >= 4:
        x = (centers - centers.mean()) / max(1, np.ptp(centers))
        perspective = float(np.polyfit(x, bounds[:, 3], 1)[0])
        baseline_bend = float(np.polyfit(x, mid, 2)[0])
    last = cells[-1][2]
    active_probes, inactive_probes = [], []
    if geometry:
        for shape, _ in structured:
            signature = _slot_signature(shape["mask"])
            for slot, contrast in shape["segmentProbes"].items():
                (active_probes if slot in signature else inactive_probes).append(contrast)
    arcs = []
    if geometry is None:
        for shape in shapes:
            mask = shape["mask"]
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            for idx, (left, top, w, h, _) in enumerate(stats[1:n], 1):
                if w < 12 or not 3 <= h <= w * .40:
                    continue
                y, x = np.where(labels[top:top+h, left:left+w] == idx)
                if np.ptp(x) >= w - 2:
                    arcs.append(float(np.polyfit((x / (w - 1)) * 2 - 1, y / mask.shape[0], 2)[0]))
    curvature = None
    if len(arcs) >= 3 and np.std(arcs) < .05:
        curvature = float(np.clip(np.median(arcs), -.08, .08))
    return {"structure": "seven_segment" if geometry else "mechanical_or_unresolved",
            "polarity": [s["polarity"] if s else None for _, _, s in cells],
            "heightPx": float(np.median(bounds[:, 3]) * height),
            "widthPx": float(np.median([(b - a) * s["bounds"][2] for a, b, s in cells if s])),
            "pitchPx": float(np.median(np.diff(centers))) if len(centers) > 1 else None,
            "stroke": float(np.median([s["stroke"] for s in shapes])),
            "contrast": float(np.median([s["contrast"] for s in shapes])),
            "alignmentResidual": float(np.std(mid)), "perspectiveHeightSlope": perspective,
            "baselineBend": baseline_bend, "wheelCurvature": curvature,
            "segmentGeometry": geometry,
            "activeSegmentContrast": float(np.median(active_probes)) if active_probes else None,
            "inactiveSegmentContrast": float(np.median(inactive_probes)) if inactive_probes else None,
            "finalWheel": {"polarity": last["polarity"], "contrast": last["contrast"],
                           "polarityDiffers": last["polarity"] != shapes[0]["polarity"]} if last else None}


def _mask_features(mask):
    binary = np.uint8(mask > 127)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = int(np.count_nonzero(hierarchy[0, :, 3] >= 0)) if hierarchy is not None else 0
    edge = np.zeros_like(binary)
    cv2.drawContours(edge, contours, -1, 1, 1)
    distance = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 3)
    blurred = cv2.GaussianBlur(binary.astype(np.float32), (3, 3), 0)
    dx, dy = (cv2.Sobel(blurred, cv2.CV_32F, a, b) for a, b in ((1, 0), (0, 1)))
    angles = (np.arctan2(dy, dx) + np.pi) % np.pi
    hist = np.bincount(np.minimum(7, np.floor(angles * (8 / np.pi)).astype(int)).ravel(),
                       weights=np.hypot(dx, dy).ravel(), minlength=8)
    hist /= max(1, np.linalg.norm(hist))
    return binary, edge.astype(bool), distance, holes, len(contours) - holes, hist


def _slot_signature(mask):
    """Coarse independent segment occupancy in a seven-slot grid."""
    points = cv2.findNonZero(mask)
    if points is None:
        return set()
    x, y, w, h = cv2.boundingRect(points)
    grid = cv2.resize(mask[y:y+h, x:x+w], (30, 48), interpolation=cv2.INTER_NEAREST)
    slots = {"a": (slice(0, 10), slice(9, 21)), "g": (slice(19, 29), slice(9, 21)),
             "d": (slice(38, 48), slice(9, 21)), "f": (slice(9, 20), slice(0, 11)),
             "b": (slice(9, 20), slice(19, 30)), "e": (slice(28, 39), slice(0, 11)),
             "c": (slice(28, 39), slice(19, 30))}
    return {name for name, roi in slots.items() if np.mean(grid[roi] > 127) > .14}


def compare_masks(observed, template, structural=None, features=None):
    """Measure overlap, correlation, contours, gradient and topology separately."""
    a, ea, da, ha, ca, ga = _mask_features(observed) if features is None else features
    b, eb, db, hb, cb, gb = _mask_features(template)
    inter = int(np.count_nonzero(a & b))
    sa, sb = int(a.sum()), int(b.sum())
    total = a.size
    dice = 2 * inter / max(1, sa + sb)
    iou = inter / max(1, sa + sb - inter)
    denom = np.sqrt(float(sa * sb * (total - sa) * (total - sb)))
    correlation = (total * inter - sa * sb) / denom if denom else 0.
    distance = (float(da[eb].mean()) + float(db[ea].mean())) / 2 if ea.any() and eb.any() else 48.
    contour = float(np.exp(-distance / 3))
    gradient = float(np.dot(ga, gb))
    topology = 1 / (1 + abs(ha - hb) + .35 * abs(ca - cb))
    score = .52 * dice + .17 * contour + .16 * max(0, correlation) + .10 * gradient + .05 * topology
    if structural is not None:
        score = .90 * score + .10 * structural
    return {"score": float(score), "dice": dice, "iou": iou, "correlation": float(correlation),
            "contour": contour, "chamferPx": distance, "gradient": gradient, "topology": topology,
            "segmentAgreement": structural}


def _align_reference(observed, template):
    """Apply the same five translation options to every reference."""
    a = np.uint8(observed > 127)
    shifted = [template]
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        shifted.append(cv2.warpAffine(template, np.float32([[1, 0, dx], [0, 1, dy]]),
                                      (template.shape[1], template.shape[0]), flags=cv2.INTER_NEAREST))
    return max(shifted, key=lambda b: np.count_nonzero(a & (b > 127)))


def _transition(shape, templates):
    """Report partial consecutive hypotheses only when two wheel bands are visible."""
    mask = shape["binary"]
    h, _ = mask.shape
    counts = np.count_nonzero(mask, axis=1)
    cut = int(h * .33) + int(np.argmin(counts[int(h*.33):max(int(h*.67), int(h*.33)+1)]))
    if (counts[cut] > .22 * counts.max() or counts[:2].max() == 0 or counts[-2:].max() == 0
            or min(counts[:cut].sum(), counts[cut:].sum()) < mask.sum() / 255 * .18):
        return None
    # Match only visible bands against bottom and top halves of reference wheels.
    upper = cv2.resize(mask[:cut], (32, 24), interpolation=cv2.INTER_NEAREST)
    lower = cv2.resize(mask[cut:], (32, 24), interpolation=cv2.INTER_NEAREST)
    scores = []
    for digit in DIGITS:
        for step in (1, -1):
            following = str((int(digit) + step) % 10)
            a, b = templates[digit][0][0], templates[following][0][0]
            s = (compare_masks(upper, a[24:])["dice"] + compare_masks(lower, b[:24])["dice"]) / 2
            scores.append((s, digit + "/" + following))
    return [{"pair": pair, "visibleBandScore": round(score, 4)}
            for score, pair in sorted(scores, reverse=True)[:3]]


def _template_choices(profile, source_hash):
    digital = profile["segmentGeometry"] is not None
    catalog = load_real_templates()
    profile["realSourceEnrolled"] = source_hash in catalog[0]
    eligible = eligible_real_templates(source_hash, "digital" if digital else "mechanical", catalog)
    profile["eligibleRealTemplates"] = len(eligible)
    stroke = profile["stroke"]
    choices = {}
    for digit in DIGITS:
        same = [row for row in eligible if row["digit"] == digit]
        same.sort(key=lambda row: abs(row["stroke"] - stroke)
                  + .30 * abs(row["aspect"] - profile["cellAspect"]))
        if digital:
            synthetic = reconstruct_segment_digit(digit, profile["segmentGeometry"])
            fallback = render_seven_segment_digit(digit)
        else:
            thickness = int(np.clip(round(stroke * 19), 2, 4))
            synthetic = render_mechanical_digit(digit, cv2.FONT_HERSHEY_SIMPLEX, thickness)
            fallback = render_mechanical_digit(digit, cv2.FONT_HERSHEY_DUPLEX, thickness)
        choices[digit] = [(synthetic, "synthetic_adapted"), (fallback, "synthetic_fallback")]
        choices[digit].extend((row["mask"], row["crop"]) for row in same[:MAX_TEMPLATES_PER_DIGIT - 2])
        if not digital and profile["wheelCurvature"]:
            choices[digit] = [(bend_digit(mask, profile["wheelCurvature"]), source)
                              for mask, source in choices[digit]]
    return choices


def _evaluate_window(image, count, source_hash):
    height, width = image.shape[:2]
    factor = min(1, MAX_CROP_WIDTH / width, 120 / height)
    if factor < 1:
        image = cv2.resize(image, (max(1, round(width * factor)), max(1, round(height * factor))),
                           interpolation=cv2.INTER_AREA)
    cells, panel = _layout(image, count)
    if not cells:
        return None
    _, top, _, bottom = panel
    profile = characterize_display(cells, bottom - top)
    profile["panelBounds"] = panel
    profile["cellAspect"] = float(np.median([shape["aspect"] for _, _, shape in cells if shape]))
    profile["analysisScale"] = factor
    templates = _template_choices(profile, source_hash)
    digital = profile["segmentGeometry"] is not None
    outcomes = []
    for _, _, shape in cells:
        if shape is None:
            outcomes.append((None, None))
            continue
        observed = shape["mask"]
        features = _mask_features(observed)
        signature = _slot_signature(observed) if digital and shape["aspect"] >= .35 else None
        ranked = {}
        for digit, references in templates.items():
            alternatives = []
            for reference, provenance in references:
                aligned = _align_reference(observed, reference)
                slots = set(SEVEN_SEGMENT_MAP[digit])
                structure = (len(slots & signature) / len(slots | signature)
                             if signature is not None else None)
                metrics = compare_masks(observed, aligned, structure, features)
                alternatives.append((metrics, aligned, provenance))
            ranked[digit] = max(alternatives, key=lambda item: item[0]["score"])
        transition = None if digital else _transition(shape, templates)
        outcomes.append((ranked, transition))
    return cells, profile, outcomes, (bottom - top, image.shape[1])


def adaptive_verification(image, reading, request_cache=None, debug_dir=None):
    parsed = parse_candidate_reading(reading)
    if parsed is None or image is None or not image.size:
        return {"status": "unsupported_or_empty"}
    cache = {} if request_cache is None else request_cache
    source_hash = SOURCE_HASH.get()
    digest = hashlib.sha256(memoryview(np.ascontiguousarray(image))).digest()
    key = ("adaptive-v1", digest, image.shape, parsed["digitCount"], source_hash)
    started = perf_counter()
    hit = key in cache
    if not hit:
        if cache.get("_adaptive_windows", 0) >= MAX_ADAPTIVE_WINDOWS:
            return {"status": "budget_exhausted"}
        cache["_adaptive_windows"] = cache.get("_adaptive_windows", 0) + 1
        cache[key] = _evaluate_window(image, parsed["digitCount"], source_hash)
    if cache[key] is None:
        return {"status": "segmentation_unavailable", "cacheHit": hit}
    cells, profile, ranked, display_shape = cache[key]
    scores, ocr_masks, best_masks = [], [], []
    for index, (expected, (results, transition)) in enumerate(zip(parsed["digits"], ranked)):
        if results is None:
            scores.append({"index": index, "status": "segmentation_unavailable"})
            ocr_masks.append(None)
            best_masks.append(None)
            continue
        order = sorted(results, key=lambda digit: results[digit][0]["score"], reverse=True)
        best, second = order[:2]
        alternative = next(d for d in order if d != expected)
        margin = results[best][0]["score"] - results[second][0]["score"]
        shape = cells[index][2]
        reliable = (results[best][0]["score"] >= MIN_DIGIT_SIMILARITY and margin >= MIN_DIGIT_MARGIN
                    and transition is None and shape["contrast"] >= 20 and shape["bounds"][3] >= .32
                    and .014 < shape["bounds"][0] < .88
                    and shape["bounds"][0] + shape["bounds"][2] < .986)
        scores.append({"index": index, "ocrDigit": expected, "visualDigit": best,
                       "reliable": bool(reliable), "margin": round(margin, 5),
                       "bestAlternativeToOcr": alternative, "transitionHypotheses": transition,
                       "candidates": {digit: {**item[0], "template": item[2]} for digit, item in results.items()}})
        ocr_masks.append(results[expected][1])
        best_masks.append(results[best][1])
    observed = np.zeros(display_shape, np.uint8)
    for left, right, shape in cells:
        if shape:
            observed[:, left:right] = cv2.resize(shape["binary"], (right-left, display_shape[0]),
                                                interpolation=cv2.INTER_NEAREST)
    expected_row = render_adaptive_sequence(cells, ocr_masks, display_shape)
    best_row = render_adaptive_sequence(cells, best_masks, display_shape)
    # Pixel overlap for the full row, including background and missing cells.
    def row_dice(row):
        a, b = observed > 127, row > 127
        return float(2 * np.count_nonzero(a & b) / max(1, np.count_nonzero(a) + np.count_nonzero(b)))

    if debug_dir is not None:
        root = Path(debug_dir)
        root.mkdir(parents=True, exist_ok=True)
        for name, frame in (("source", image), ("observed", observed), ("ocr_sequence", expected_row),
                            ("competing_sequence", best_row),
                            ("ocr_photometric", render_adaptive_sequence(cells, ocr_masks, display_shape, gray=True))):
            cv2.imwrite(str(root / f"{name}.png"), frame)
        for index, ((_, _, shape), expected, best) in enumerate(zip(cells, ocr_masks, best_masks)):
            if shape is not None:
                for name, mask in (("observed", shape["mask"]), ("ocr", expected), ("alternative", best)):
                    cv2.imwrite(str(root / f"digit_{index}_{name}.png"), mask)
    return {"status": "diagnostic", "profile": profile, "cacheHit": hit,
            "verificationSeconds": perf_counter() - started, "cells": scores,
            "ocrSequenceDice": row_dice(expected_row), "visualSequenceDice": row_dice(best_row),
            "reliableCount": sum(cell.get("reliable", False) for cell in scores),
            "visualDigits": "".join(cell.get("visualDigit", "?") for cell in scores),
            "segmentationBoundaries": [cells[0][0]] + [right for _, right, _ in cells],
            "safeToCorrect": False}

