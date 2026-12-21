
"""Shadow-mode visual verification for odometer OCR."""

import os
import time
import re
import pathlib
import cv2
from analysis.diagnostics import diagnostic_print as print

from analysis.odometer_localization import (
    locate_odometer_windows,
)

from analysis.visual_verification import (
    verify_odometer_candidate,
)


MAX_WINDOWS = 3
MAX_DIAGNOSTIC_READINGS = int(os.getenv("OCR_VISUAL_MAX_CANDIDATES", "4"))
MAX_PROPOSALS_PER_CANDIDATE = int(os.getenv("OCR_VISUAL_MAX_PROPOSALS", "2"))
MAX_CANDIDATE_WINDOW_PAIRS = int(os.getenv("OCR_VISUAL_MAX_PAIRS", "8"))


def emit_shadow_result(diagnostic):
    print(f"[OCR-VISUAL-SHADOW-RESULT] {diagnostic}", flush=True)


def select_diagnostic_candidates(candidates, legacy_key=None):
    """Bound candidates by distinct readings; keep winner first, dedupe variants."""
    ordered = sorted(candidates, key=lambda c: c.get("key") != legacy_key)
    selected, seen_readings, seen_physical = [], set(), set()
    duplicates = 0
    for candidate in ordered:
        if not candidate.get("valid") or not candidate.get("reading"):
            continue
        reading_key = str(candidate["reading"])
        parent = (candidate.get("provenance") or {}).get("parent_frame_id")
        physical = (parent, tuple(candidate.get("box_signature", ())))
        # Same reading from same physical source is a redundant preprocessing vote.
        if (reading_key, physical) in seen_physical:
            duplicates += 1
            continue
        if reading_key not in seen_readings and len(seen_readings) >= MAX_DIAGNOSTIC_READINGS:
            continue
        seen_readings.add(reading_key)
        seen_physical.add((reading_key, physical))
        selected.append(candidate)
    return selected, duplicates, max(0, len(candidates) - len(selected) - duplicates)


def run_visual_shadow_candidates(candidates, legacy_key=None):
    """Sequential, request-wide bounded candidate verification (diagnostic only)."""
    if os.getenv("OCR_VISUAL_SHADOW", "0") != "1":
        return {"results": [], "duplicates": 0, "budgetSkips": 0, "pairs": 0}
    selected, duplicates, skips = select_diagnostic_candidates(candidates, legacy_key)
    results, pairs = [], 0
    request_cache = {}
    for candidate in selected:
        if pairs >= MAX_CANDIDATE_WINDOW_PAIRS:
            skips += 1
            continue
        remaining_pairs = MAX_CANDIDATE_WINDOW_PAIRS - pairs
        window_budget = min(MAX_PROPOSALS_PER_CANDIDATE, remaining_pairs)
        if window_budget < 1:
            skips += 1
            continue
        family = candidate.get("displayFamily", "all")
        verified = run_visual_shadow(
            candidate["image"], candidate.get("detections", []), candidate["reading"],
            family=family, provenance=candidate.get("provenance"),
            trial_name=candidate.get("trialName"),
            direct_window=candidate.get("directWindow", False),
            max_windows=window_budget,
            request_cache=request_cache,
        )
        results.extend(verified)
        # Pair budget counts candidate-window pairs; each is checked against at most two families.
        pairs += window_budget
    return {"results": results, "duplicates": duplicates, "budgetSkips": skips, "pairs": pairs}


def run_visual_shadow(
    image,
    detections,
    reading,
    family="all",
    provenance=None,
    trial_name=None,
    direct_window=False,
    max_windows=12,
    request_cache=None,
):
    """Evaluate visual evidence without changing OCR results."""

    if os.getenv(
        "OCR_VISUAL_SHADOW", "0"
    ) != "1":
        return []

    started = time.perf_counter()
    results = []
    if request_cache is None:
        request_cache = {}

    try:

        meta = provenance or {}
        if image is None or not detections:
            results.append({"status": "skipped", "reason": "missing_image_or_detections", "trialName": trial_name})
            return results

        if meta and not meta.get("available", False):
            results.append({"status": "skipped", "reason": "provenance_unavailable", "trialName": trial_name})
            return results
        dims = meta.get("image_dimensions")
        if dims and (int(dims.get("height", -1)), int(dims.get("width", -1))) != image.shape[:2]:
            results.append({"status": "skipped", "reason": "frame_dimension_mismatch", "trialName": trial_name})
            return results

        if reading is None:
            results.append({"status": "skipped", "reason": "missing_candidate_reading", "trialName": trial_name})
            return results

        reading = str(reading)

        if reading.endswith(".0"):
            reading = reading[:-2]

        if not re.fullmatch(
            r"\d{3,7}(?:\.\d)?",
            reading,
        ):
            results.append({"status": "skipped", "reason": "unsupported_candidate_format", "trialName": trial_name})
            return results

        digits = reading.replace(".", "")

        if family == "all":
            families = (
                "mechanical",
                "digital",
            )
        elif family in (
            "mechanical",
            "digital",
        ):
            families = (family,)
        else:
            return results

        localization_started = time.perf_counter()
        proposals = ([{"image": image, "sourceText": reading,
                       "leftPadding": 0.0, "rightPadding": 0.0}]
                     if direct_window else locate_odometer_windows(
                         image, detections, max_windows=max_windows, provenance=provenance))
        localization_elapsed = time.perf_counter() - localization_started

        # Prefer windows linked to the OCR reading.
        linked = [
            proposal
            for proposal in proposals
            if str(
                proposal["sourceText"]
            ).replace(".", "") == digits
        ]

        print(
            "[OCR-VISUAL-SHADOW] "
            f"reading={reading} "
            f"proposals={len(proposals)} "
            f"linked={len(linked)}",
            flush=True,
        )

        for proposal_index, proposal in enumerate(linked[:min(MAX_WINDOWS, max_windows)]):

            crop = proposal["image"]

            for display_family in families:

                verify_started = time.perf_counter()
                debug_root = os.getenv("OCR_VISUAL_DEBUG_DIR")
                debug_dir = None
                if debug_root:
                    debug_dir = pathlib.Path(debug_root) / re.sub(r"[^A-Za-z0-9_.-]", "_", str(trial_name or "candidate"))
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(debug_dir / "localized_window.png"), crop)
                result = verify_odometer_candidate(
                    crop,
                    reading,
                    family=display_family,
                    debug_dir=debug_dir,
                    request_cache=request_cache,
                )

                if result is None:
                    continue
                verification_elapsed = time.perf_counter() - verify_started

                diagnostic = {
                    "trialName": trial_name,
                    "frameId": meta.get("frame_id"),
                    "parentFrameId": meta.get("parent_frame_id"),
                    "orientation": meta.get("orientation"),
                    "imageDimensions": meta.get("image_dimensions"),
                    "coordinateSpace": meta.get("coordinate_space"),
                    "preprocessing": meta.get("preprocessing"),
                    "localizationSeconds": round(localization_elapsed, 6),
                    "verificationSeconds": round(verification_elapsed, 6),
                    "ocrReading": reading,
                    "visualReading": result.get(
                        "visualReading"
                    ),
                    "family": display_family,
                    "status": result.get("status"),
                    "agreement": result.get(
                        "agreement"
                    ),
                    "expectedSimilarity": result.get(
                        "expectedSimilarity"
                    ),
                    "visualSimilarity": result.get(
                        "visualSimilarity"
                    ),
                    "reliableCount": result.get(
                        "reliableCount"
                    ),
                    "disagreements": result.get(
                        "disagreements", []
                    ),
                    "digitResults": result.get("digitResults", []),
                    "digitCount": result.get("digitCount"),
                    "agreementCount": result.get("agreementCount"),
                    "decimalVerified": result.get("decimalVerified", False),
                    "ocrDigitCount": result.get("ocrDigitCount"),
                    "independentDigitCount": result.get("independentDigitCount"),
                    "countAgreement": result.get("countAgreement"),
                    "countAlternatives": result.get("countAlternatives", []),
                    "countHypotheses": result.get("countHypotheses", []),
                    "segmentationCoverage": result.get("segmentationCoverage"),
                    "uncertaintyReasons": result.get("uncertaintyReasons", []),
                    "decimalEvidence": result.get("decimalEvidence", {}),
                    "requiresReview": result.get(
                        "requiresReview", True
                    ),
                    "sourceText": proposal[
                        "sourceText"
                    ],
                    "leftPadding": proposal[
                        "leftPadding"
                    ],
                    "rightPadding": proposal[
                        "rightPadding"
                    ],
                    "safeToCorrect": False,
                }

                if os.getenv("OCR_VISUAL_ADAPTIVE") == "1":
                    from analysis.adaptive_reconstruction import adaptive_verification

                    try:
                        adaptive_dir = (debug_dir / f"adaptive_{proposal_index}_{display_family}"
                                        if debug_dir else None)
                        diagnostic["adaptive"] = adaptive_verification(
                            crop, reading, request_cache=request_cache, debug_dir=adaptive_dir,
                        )
                    except Exception as exc:
                        diagnostic["adaptive"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

                results.append(diagnostic)

                emit_shadow_result(diagnostic)

        return results

    except Exception as exc:

        # Verification must never break legacy OCR.
        print(
            "[OCR-VISUAL-SHADOW-ERROR] "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        return results

    finally:

        elapsed = (
            time.perf_counter() - started
        )

        print(
            "[OCR-VISUAL-SHADOW-END] "
            f"results={len(results)} "
            f"elapsed={elapsed:.3f}s "
            "legacyResultUnchanged=True",
            flush=True,
        )
