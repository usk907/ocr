
"""Shadow-mode visual verification for odometer OCR."""

import os
import time
import re

from analysis.odometer_localization import (
    locate_odometer_windows,
)

from analysis.visual_verification import (
    verify_odometer_candidate,
)


MAX_WINDOWS = 3


def run_visual_shadow(
    image,
    detections,
    reading,
    family="all",
    provenance=None,
    trial_name=None,
    direct_window=False,
):
    """Evaluate visual evidence without changing OCR results."""

    if os.getenv(
        "OCR_VISUAL_SHADOW", "0"
    ) != "1":
        return []

    started = time.perf_counter()
    results = []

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
                         image, detections, max_windows=12, provenance=provenance))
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

        for proposal in linked[:MAX_WINDOWS]:

            crop = proposal["image"]

            for display_family in families:

                verify_started = time.perf_counter()
                result = verify_odometer_candidate(
                    crop,
                    reading,
                    family=display_family,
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

                results.append(diagnostic)

                print(
                    "[OCR-VISUAL-SHADOW-RESULT] "
                    f"{diagnostic}",
                    flush=True,
                )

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
