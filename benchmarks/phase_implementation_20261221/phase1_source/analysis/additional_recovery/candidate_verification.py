"""Independent candidate verification and replacement acceptance gate."""

from typing import Any, Dict, List, Optional, Tuple


def _aggregate_candidates(raw_candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse identical interpretations across sources/orientations and count support."""
    by_key: Dict[Tuple[Any, int, str], Dict[str, Any]] = {}
    for c in raw_candidates:
        key = (c["value"], int(c["ori"]), str(c.get("decimal_status") or ""))
        cur = by_key.get(key)
        if cur is None:
            item = dict(c)
            item["sources"] = {c["source"]}
            by_key[key] = item
        else:
            cur["agree_count"] += int(c.get("agree_count", 1))
            cur["confidence"] = round(max(float(cur["confidence"]), float(c["confidence"])), 3)
            cur["ocr_confidence"] = round(max(float(cur["ocr_confidence"]), float(c["ocr_confidence"])), 3)
            cur["landmark_score"] = max(float(cur.get("landmark_score", 0.0)), float(c.get("landmark_score", 0.0)))
            cur["explicit_odo"] = bool(cur.get("explicit_odo") or c.get("explicit_odo"))
            cur["sources"].add(c["source"])
            if float(c.get("decimal_confidence") or 0.0) > float(cur.get("decimal_confidence") or 0.0):
                cur["decimal_confidence"] = c.get("decimal_confidence")
    agg = list(by_key.values())
    for item in agg:
        item["source_count"] = len(item.pop("sources", set()))
    return agg


def _candidate_score(c: Dict[str, Any]) -> Tuple[float, int, float]:
    dig_len = len(str(c["digits"]))
    base = (
        float(c.get("ocr_confidence") or 0.0)
        + 0.35 * bool(c.get("explicit_odo"))
        + 0.25 * (float(c.get("landmark_score") or 0.0) > 1.0)
        + 0.15 * min(3, int(c.get("agree_count") or 1))
        + 0.20 * (dig_len >= 5)
        + 0.15 * (dig_len == 6)
        + 0.22 * (c.get("decimal_status") == "decimal")
        + 0.12 * (c.get("decimal_status") == "whole")
        - 0.40 * (c.get("decimal_status") == "ambiguous")
        - 0.30 * (float(c.get("landmark_score") or 0.0) < 0.0)
    )
    return (round(base, 4), int(c.get("agree_count") or 1), float(c.get("confidence") or 0.0))


def verify_and_select_replacement(
    raw_candidates: List[Dict[str, Any]],
    extracted: Dict[str, Any],
    detections: List[Dict[str, Any]],
    pass_used: str,
    eligibility_reasons: List[str],
    baseline_is_clock: bool,
    baseline_upside_down: bool,
) -> Dict[str, Any]:
    """Evaluate recovered candidates against baseline using conservative acceptance gates."""
    odo = extracted.get("odometer") if isinstance(extracted.get("odometer"), dict) else None
    orig_val = odo.get("value") if odo else None
    orig_raw = str(orig_val).replace(".", "") if orig_val is not None else ""
    orig_conf = float(odo.get("confidence") or 0.0) if odo else 0.0
    orig_dec = odo.get("decimalStatus") if odo else None

    aggregated = _aggregate_candidates(raw_candidates)
    # Require independent agreement (>= 2 variant/source reads) OR strong explicit-anchor single read
    verified_pool = [
        c for c in aggregated
        if (int(c.get("agree_count") or 0) >= 2 and float(c.get("ocr_confidence") or 0.0) >= 0.80)
        or (c.get("explicit_odo") and float(c.get("ocr_confidence") or 0.0) >= 0.88 and int(c.get("agree_count") or 0) >= 1)
    ]

    best_rec = max(verified_pool, key=_candidate_score) if verified_pool else None

    # Special safety case: baseline itself was a clock or upside-down short false read
    if baseline_is_clock and best_rec is None:
        return {
            "decision": "clear_false_baseline",
            "reason": "clock_baseline_cleared_no_odometer_found",
            "proposed": None,
            "candidates_considered": len(aggregated),
        }

    if best_rec is None:
        if baseline_upside_down and len(orig_raw) <= 4:
            return {
                "decision": "clear_false_baseline",
                "reason": "upside_down_short_garble_cleared",
                "proposed": None,
                "candidates_considered": len(aggregated),
            }
        return {
            "decision": "keep_baseline",
            "reason": "no_verified_recovery_candidate",
            "proposed": None,
            "candidates_considered": len(aggregated),
        }

    rec_val = best_rec["value"]
    rec_digits = str(best_rec["digits"])
    rec_dec = best_rec.get("decimal_status")
    rec_dec_conf = float(best_rec.get("decimal_confidence") or 0.0)

    # Same numeric reading AND same decimal interpretation -> check if baseline already good
    if orig_val is not None and float(orig_val) == float(rec_val):
        return {
            "decision": "keep_baseline",
            "reason": "recovery_agrees_with_baseline",
            "proposed": best_rec,
            "candidates_considered": len(aggregated),
        }

    # Gate checks before replacing a non-null baseline reading
    if orig_val is not None and not baseline_is_clock:
        # 1. Missing leading digit fix (e.g. '77062' -> '177062', '8504' -> '18504.3'): must endwith integer part
        orig_int = str(int(float(orig_val)))
        is_prefix_fix = (
            len(rec_digits) > len(orig_int)
            and rec_digits.endswith(orig_int)
            and best_rec["agree_count"] >= 2
        )
        # 2. Speedo/gear tick unmerge + optional decimal scale (e.g. '290365' -> '90365.7', '256911' -> '56911.1')
        is_tick_unmerge = (
            "speedo_gear_tick_merge_risk" in eligibility_reasons
            and len(orig_raw) == 6
            and orig_raw[0] in ("1", "2", "3", "4")
            and rec_digits.startswith(orig_raw[1:])
            and "mech_tick_right_shift" in best_rec.get("source", "")
        )
        # 3. Same 6-digit string with verified visual decimal scale fix (e.g. 390094 -> 39009.4, 477492 -> 47749.2)
        is_decimal_scale_fix = (
            orig_raw.isdigit()
            and rec_digits == orig_raw
            and rec_dec in ("decimal", "whole")
            and rec_dec != orig_dec
            and rec_dec_conf >= 0.85
            and not (orig_dec == "whole" and float(odo.get("decimalPlacementConfidence") or 0.0) >= 0.90 and rec_dec_conf < 0.92)
        )
        # 4. Upright landmark orientation supersedes upside-down/wrong-angle garble (e.g. 92961 -> 19626, 80010 -> 65165, 5516 -> 114176)
        is_orientation_fix = (
            (baseline_upside_down or len(orig_raw) <= 4 or "low_ocr_recognition" in eligibility_reasons or "rotated_non_high_confidence" in eligibility_reasons)
            and best_rec["landmark_score"] >= 1.5
            and best_rec["agree_count"] >= 2
            and float(best_rec["ocr_confidence"]) >= max(0.86, orig_conf - 0.05)
        )
        # 5. Scratched/trailing digit repair on mechanical dial when decimal-wheel verified and strong agreement
        is_digit_repair = (
            best_rec.get("is_mechanical")
            and rec_dec in ("decimal", "whole")
            and rec_dec_conf >= 0.88
            and best_rec["agree_count"] >= 2
            and float(best_rec.get("ocr_confidence") or 0.0) >= 0.88
            and (orig_conf < 0.90 or orig_dec is None or "low_ocr_recognition" in eligibility_reasons)
        )
        if not (is_prefix_fix or is_tick_unmerge or is_decimal_scale_fix or is_orientation_fix or is_digit_repair):
            return {
                "decision": "keep_baseline",
                "reason": "replacement_gate_not_stronger_than_baseline",
                "proposed": best_rec,
                "candidates_considered": len(aggregated),
            }

    # If decimal placement itself is uncertain on a 6-digit mechanical recovery, keep requiresReview=True
    if best_rec.get("is_mechanical") and rec_dec == "ambiguous":
        return {
            "decision": "keep_baseline" if orig_val is None else "keep_baseline",
            "reason": "recovered_mechanical_decimal_ambiguous",
            "proposed": best_rec,
            "candidates_considered": len(aggregated),
        }

    return {
        "decision": "replace_baseline",
        "reason": "accepted_verified_recovery",
        "proposed": best_rec,
        "candidates_considered": len(aggregated),
    }
