
"""Independent visual verification of OCR odometer candidates."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from analysis.digit_segmentation import segment_digits
from analysis.digit_templates import get_digit_templates
from analysis.display_reconstruction import (
    parse_candidate_reading,
    reconstruct_display,
)


DIGITS = "0123456789"

# Provisional development thresholds.
MIN_DIGIT_SIMILARITY = 0.72
MIN_DIGIT_MARGIN = 0.08
MIN_DISPLAY_SIMILARITY = 0.78


@lru_cache(maxsize=2)
def prepare_template_bank(family):
    """Prepare cached binary template arrays."""

    library = get_digit_templates(family)

    images = []
    labels = []
    masks = []

    for digit in DIGITS:
        for template in library[digit]:

            image = template["image"]

            if image.shape != (48, 32):
                continue

            binary = (
                image > 127
            ).astype(np.float32)

            images.append(binary.reshape(-1))
            labels.append(digit)
            masks.append(image)

    if not images:
        return None

    matrix = np.asarray(
        images,
        dtype=np.float32,
    )

    return {
        "matrix": matrix,
        "areas": matrix.sum(axis=1),
        "labels": np.asarray(labels),
        "masks": masks,
    }


def shifted_variants(image):
    """Allow small alignment differences."""

    binary = (
        image > 127
    ).astype(np.uint8)

    variants = []

    for dx, dy in (
        (0, 0),
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ):

        matrix = np.float32([
            [1, 0, dx],
            [0, 1, dy],
        ])

        shifted = cv2.warpAffine(
            binary,
            matrix,
            (32, 48),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        variants.append(
            shifted.reshape(-1)
        )

    return np.asarray(
        variants,
        dtype=np.float32,
    )


def calculate_template_scores(
    image,
    bank,
):
    """Compare digit masks using Dice and IoU similarity."""

    variants = shifted_variants(image)

    areas = variants.sum(
        axis=1,
        keepdims=True,
    )

    intersections = (
        variants @ bank["matrix"].T
    )

    combined_areas = (
        areas + bank["areas"][None, :]
    )

    dice = (
        2.0 * intersections
        / np.maximum(combined_areas, 1.0)
    )

    union = (
        combined_areas - intersections
    )

    iou = (
        intersections
        / np.maximum(union, 1.0)
    )

    similarity = (
        0.70 * dice
        + 0.30 * iou
    )

    return similarity.max(axis=0)


def rank_digit_candidates(
    cell,
    family="mechanical",
):
    """Compare one observed cell against digits 0-9."""

    bank = prepare_template_bank(family)

    if bank is None:
        return None

    candidates = cell.get(
        "candidates",
        [],
    )

    if not candidates:
        return None

    best_scores = np.full(
        len(bank["labels"]),
        -1.0,
        dtype=np.float32,
    )

    for candidate in candidates:

        image = candidate["image"]

        if image.shape != (48, 32):
            continue

        scores = calculate_template_scores(
            image,
            bank,
        )

        best_scores = np.maximum(
            best_scores,
            scores,
        )

    if np.max(best_scores) < 0:
        return None

    ranked = []

    for digit in DIGITS:

        indices = np.flatnonzero(
            bank["labels"] == digit
        )

        if indices.size == 0:
            continue

        best_index = int(
            indices[
                np.argmax(
                    best_scores[indices]
                )
            ]
        )

        ranked.append({
            "digit": digit,
            "similarity": float(
                best_scores[best_index]
            ),
            "template": bank["masks"][
                best_index
            ],
        })

    ranked.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return ranked


def verify_digit(
    cell,
    expected_digit,
    family="mechanical",
):
    """Verify one OCR digit and identify alternatives."""

    ranked = rank_digit_candidates(
        cell,
        family,
    )

    if not ranked or len(ranked) < 2:
        return None

    best = ranked[0]
    second = ranked[1]

    expected = next(
        (
            item for item in ranked
            if item["digit"] == expected_digit
        ),
        None,
    )

    if expected is None:
        return None

    margin = (
        best["similarity"]
        - second["similarity"]
    )

    reliable = (
        best["similarity"]
        >= MIN_DIGIT_SIMILARITY
        and margin >= MIN_DIGIT_MARGIN
    )

    agrees = (
        best["digit"] == expected_digit
    )

    return {
        "index": cell["index"],
        "expectedDigit": expected_digit,
        "visualDigit": best["digit"],
        "expectedSimilarity": round(
            expected["similarity"], 4
        ),
        "visualSimilarity": round(
            best["similarity"], 4
        ),
        "margin": round(margin, 4),
        "reliable": reliable,
        "agrees": agrees,
        "expectedTemplate": expected["template"],
        "visualTemplate": best["template"],
        "alternatives": [
            {
                "digit": item["digit"],
                "similarity": round(
                    item["similarity"], 4
                ),
            }
            for item in ranked[:3]
        ],
    }


def restore_decimal_position(
    digits,
    decimal_position,
):
    """Preserve the existing OCR decimal hypothesis."""

    if decimal_position is None:
        return digits

    return (
        digits[:decimal_position]
        + "."
        + digits[decimal_position:]
    )


def verify_odometer_candidate(
    image,
    reading,
    family="mechanical",
    debug_dir=None,
):
    """Compare a localized window against an OCR reading."""

    parsed = parse_candidate_reading(
        reading
    )

    if parsed is None:
        return None

    if family not in (
        "mechanical",
        "digital",
    ):
        return None

    # Digital decimal points need separate localization.
    # Do not force them into equal-width digit cells.
    if (
        family == "digital"
        and parsed["hasDecimal"]
    ):
        return {
            "reading": parsed["text"],
            "family": family,
            "status": "unsupported_decimal_layout",
            "requiresReview": True,
            "decimalVerified": False,
            "safeToCorrect": False,
        }

    segmentation = segment_digits(
        image,
        parsed["digitCount"],
    )

    if segmentation is None:
        return None

    results = []

    for cell, expected_digit in zip(
        segmentation["cells"],
        parsed["digits"],
    ):

        result = verify_digit(
            cell,
            expected_digit,
            family,
        )

        if result is None:
            return {
                "reading": parsed["text"],
                "family": family,
                "status": "incomplete_segmentation",
                "requiresReview": True,
                "decimalVerified": False,
                "safeToCorrect": False,
            }

        results.append(result)

    digit_count = len(results)

    agreement_count = sum(
        result["agrees"]
        for result in results
    )

    reliable_count = sum(
        result["reliable"]
        for result in results
    )

    expected_similarity = float(
        np.mean([
            result["expectedSimilarity"]
            for result in results
        ])
    )

    visual_similarity = float(
        np.mean([
            result["visualSimilarity"]
            for result in results
        ])
    )

    agreement = (
        agreement_count / digit_count
    )

    visual_digits = "".join(
        result["visualDigit"]
        for result in results
    )

    visual_reading = restore_decimal_position(
        visual_digits,
        parsed["decimalPosition"],
    )

    disagreements = [
        {
            "index": result["index"],
            "ocrDigit": result["expectedDigit"],
            "visualDigit": result["visualDigit"],
            "margin": result["margin"],
            "reliable": result["reliable"],
        }
        for result in results
        if not result["agrees"]
    ]

    strong_agreement = (
        agreement_count == digit_count
        and reliable_count == digit_count
        and expected_similarity
        >= MIN_DISPLAY_SIMILARITY
    )

    strong_disagreement = any(
        result["reliable"]
        and not result["agrees"]
        for result in results
    )

    if strong_agreement:
        status = "digit_agreement"
    elif strong_disagreement:
        status = "digit_disagreement"
    else:
        status = "uncertain"

    expected_reconstruction = reconstruct_display(
        parsed["text"],
        family=family,
        selected_templates=[
            result["expectedTemplate"]
            for result in results
        ],
    )

    visual_reconstruction = reconstruct_display(
        visual_reading,
        family=family,
        selected_templates=[
            result["visualTemplate"]
            for result in results
        ],
    )

    if debug_dir is not None:
        root = Path(debug_dir)
        root.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "source_window.png"), image)
        for index, (cell, result) in enumerate(zip(segmentation["cells"], results)):
            for candidate_index, candidate in enumerate(cell.get("candidates", [])):
                cv2.imwrite(str(root / f"digit_{index}_cell_{candidate_index}.png"), candidate["image"])
            cv2.imwrite(str(root / f"digit_{index}_expected_template.png"), result["expectedTemplate"])
            cv2.imwrite(str(root / f"digit_{index}_best_template.png"), result["visualTemplate"])
        cv2.imwrite(str(root / "reconstructed_ocr.png"), expected_reconstruction["image"])
        cv2.imwrite(str(root / "reconstructed_visual.png"), visual_reconstruction["image"])

    # Remove NumPy arrays from per-digit diagnostics.
    diagnostics = [
        {
            key: value
            for key, value in result.items()
            if key not in (
                "expectedTemplate",
                "visualTemplate",
            )
        }
        for result in results
    ]

    print(
        "[OCR-VISUAL] "
        f"ocr={parsed['text']} "
        f"visual={visual_reading} "
        f"family={family} "
        f"agreement={agreement:.3f} "
        f"expectedSimilarity="
        f"{expected_similarity:.3f} "
        f"visualSimilarity="
        f"{visual_similarity:.3f} "
        f"status={status}",
        flush=True,
    )

    return {
        "reading": parsed["text"],
        "visualReading": visual_reading,
        "family": family,
        "status": status,
        "digitCount": digit_count,
        "agreementCount": agreement_count,
        "reliableCount": reliable_count,
        "agreement": round(agreement, 4),
        "expectedSimilarity": round(
            expected_similarity, 4
        ),
        "visualSimilarity": round(
            visual_similarity, 4
        ),
        "disagreements": disagreements,
        "digitResults": diagnostics,
        "requiresReview": (
            not strong_agreement
            or parsed["hasDecimal"]
        ),
        # Decimal placement is not independently
        # verified by this module.
        "decimalVerified": False,

        # Shadow mode: never overwrite OCR yet.
        "safeToCorrect": False,

        "expectedReconstruction": (
            expected_reconstruction
        ),
        "visualReconstruction": (
            visual_reconstruction
        ),
    }
