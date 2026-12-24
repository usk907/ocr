"""Isolated hybrid V4 experiment; never used by production API routes."""
from __future__ import annotations

import time
from typing import Any, Callable, Optional


FALLBACK_REASONS = ("no_display_region", "no_valid_primary_reading",
                    "suspicious_or_incomplete_crop", "credible_rotation_conflict")


def _fallback_candidate(response: Any) -> Optional[str]:
    if not isinstance(response, dict):
        return None
    # Legacy parser's candidateParameters survive even when its response asks
    # for a retake and clears extractedData. Retain the literal digit string.
    params = response.get("candidateParameters")
    if isinstance(params, list):
        for item in params:
            if isinstance(item, dict) and item.get("field") == "odometer":
                value = item.get("digits", item.get("value"))
                if value is not None:
                    return str(value)
    extracted = response.get("extractedData")
    odo = extracted.get("odometer") if isinstance(extracted, dict) else None
    if isinstance(odo, dict):
        value = odo.get("digits", odo.get("value"))
        if value is not None:
            return str(value)
    direct = response.get("candidate", response.get("odometer"))
    return None if direct is None else str(direct)


def _fallback_has_text(response: Any) -> bool:
    return bool(isinstance(response, dict) and response.get("allDetectedData"))


def _legacy_orientation(response: Any) -> tuple[Optional[int], Optional[str]]:
    if not isinstance(response, dict): return None, None
    pass_name = response.get("passUsed")
    if not isinstance(pass_name, str): return None, None
    name = pass_name.lower()
    if name.startswith("rotated_90_cw"): return 90, pass_name
    if name.startswith("rotated_90_ccw"): return 270, pass_name
    if name.startswith("rotated_180"): return 180, pass_name
    if name.startswith("original"): return 0, pass_name
    return None, pass_name


class HybridV4Pipeline:
    """Run detector-first primary, conditionally collect legacy full-image evidence.

    The fallback callback has signature ``callback(image, context)``. It should
    enforce its own execution deadline; TimeoutError and other recoverable
    exceptions are converted into a recorded fallback outcome.
    """
    def __init__(self, primary: Any, fallback: Optional[Callable], timeout_seconds: float = 90.0):
        self.primary = primary
        self.fallback = fallback
        self.timeout_seconds = float(timeout_seconds)

    @staticmethod
    def fallback_triggers(primary: dict[str, Any]) -> list[str]:
        reasons = []
        status = primary.get("status")
        if status == "NO_DETECTION": reasons.append("no_display_region")
        if status in ("NO_VALID_READING", "INVALID_CROP"): reasons.append("no_valid_primary_reading")
        categories = set(primary.get("diagnostic_failure_categories") or [])
        if categories.intersection(("WRONG_REGION", "CROP_TRUNCATED", "OCR_TRUNCATED")):
            reasons.append("suspicious_or_incomplete_crop")
        if "ROTATION_CONFLICT" in categories:
            reasons.append("credible_rotation_conflict")
        if status == "POSSIBLE_TRUNCATION":
            reasons.append("suspicious_or_incomplete_crop")
        return list(dict.fromkeys(reasons))

    def analyze(self, image, context: Any = None) -> dict[str, Any]:
        started = time.perf_counter()
        primary = self.primary.analyze(image)
        primary_ms = (time.perf_counter() - started) * 1000
        triggers = self.fallback_triggers(primary)
        if not triggers or self.fallback is None:
            return {"primary": primary, "fallback": {"invoked": False,
                "invocation_reasons": triggers, "candidate": None, "relation": "not_invoked",
                "incremental_runtime_ms": 0.0},
                "selected_candidate": primary.get("selected_candidate"),
                "status": primary.get("status"), "review_required": bool(primary.get("review_required", True)),
                "primary_runtime_ms": round(primary_ms, 2), "fallback_incremental_runtime_ms": 0.0,
                "total_runtime_ms": round(primary_ms, 2), "fallback_invoked": False}

        fallback_start = time.perf_counter()
        try:
            legacy = self.fallback(image, context)
            fallback_ms = (time.perf_counter() - fallback_start) * 1000
            candidate = _fallback_candidate(legacy)
            primary_candidate = primary.get("selected_candidate")
            fallback_orientation, pass_name = _legacy_orientation(legacy)
            primary_orientation = primary.get("selected_angle")
            orientation_relation = ("unavailable" if fallback_orientation is None or primary_orientation is None else
                "agrees" if int(primary_orientation) == fallback_orientation else "conflicts")
            if primary_candidate is not None and candidate is not None:
                relation = "agrees" if str(primary_candidate) == candidate else "conflicts"
            elif primary_candidate is None and candidate is not None:
                relation = "additional_evidence"
            elif not _fallback_has_text(legacy):
                relation = "no_text"
            else:
                relation = "no_valid_fallback_reading"
            fallback_record = {"invoked": True, "invocation_reasons": triggers,
                "candidate": candidate, "relation": relation, "raw_response": legacy,
                "legacy_pass_used": pass_name, "legacy_orientation_angle": fallback_orientation,
                "orientation_relation": orientation_relation,
                "incremental_runtime_ms": round(fallback_ms, 2), "timed_out": fallback_ms > self.timeout_seconds * 1000}
            if fallback_record["timed_out"]:
                fallback_record["relation"] = "timeout_after_return"
        except TimeoutError as exc:
            fallback_ms = (time.perf_counter() - fallback_start) * 1000
            fallback_record = {"invoked": True, "invocation_reasons": triggers, "candidate": None,
                "relation": "timeout", "error": f"{type(exc).__name__}: {exc}",
                "incremental_runtime_ms": round(fallback_ms, 2), "timed_out": True}
        except Exception as exc:
            fallback_ms = (time.perf_counter() - fallback_start) * 1000
            fallback_record = {"invoked": True, "invocation_reasons": triggers, "candidate": None,
                "relation": "recoverable_error", "error": f"{type(exc).__name__}: {exc}",
                "incremental_runtime_ms": round(fallback_ms, 2), "timed_out": False}

        relation = fallback_record["relation"]
        # Fallback is evidence only. It cannot silently replace the primary.
        selected = primary.get("selected_candidate")
        review = bool(primary.get("review_required", True)) or relation in ("conflicts", "additional_evidence", "timeout", "recoverable_error", "timeout_after_return")
        status = primary.get("status")
        if relation == "conflicts": status = "REVIEW_REQUIRED"
        elif relation == "additional_evidence" and status == "NO_VALID_READING": status = "REVIEW_REQUIRED"
        return {"primary": primary, "fallback": fallback_record,
            "selected_candidate": selected, "status": status, "review_required": review,
            "primary_runtime_ms": round(primary_ms, 2),
            "fallback_incremental_runtime_ms": round(fallback_ms, 2),
            "total_runtime_ms": round(primary_ms + fallback_ms, 2), "fallback_invoked": True}
