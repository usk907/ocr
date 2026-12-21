import math
import re
import cv2
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from analysis.decimal_wheel import analyze_decimal_wheel, _extract_wheel_core
from analysis.dashboard import geometry, parse_reading

SPEEDO_TICKS = {
    0,
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,
    110,
    120,
    130,
    140,
    160,
    180,
    200,
    220,
    240,
    260,
}

TIME_RE = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?(\s?[ap]m)?$", re.IGNORECASE)
TEMP_RE = re.compile(r"^(-?\d{1,2}(?:\.\d)?)\s?[°º]?\s?([cf])\b", re.IGNORECASE)
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d{1,2})?)(?=\s*(?:km|mi|miles)?(?:\b|$))",
    re.IGNORECASE,
)
KM_ATTACHED_RE = re.compile(r"(\d+(?:\.\d{1,2})?)\s*(km|mi|miles)\b", re.IGNORECASE)
FUEL_ECON_RE = re.compile(r"(l/100|100\s*km|km/l|mpg)", re.IGNORECASE)

ODO_KW_RE = re.compile(r"[A-Z]?([AO0]D[O0]|TOTAL)\b", re.IGNORECASE)
TRIP_KW_RE = re.compile(r"\bTR[I1L]P(?:\s*[AB]|[AB12])?\b", re.IGNORECASE)
TRIP_AB_RE = re.compile(r"\bTR[I1L]P\s*([AB])\b", re.IGNORECASE)


DIGIT_TOKEN_RE = re.compile(r"(?<!\d)\d+(?!\d)")
PHONE_10_RE = re.compile(r"^[6-9]\d{9}$")


def confidence_level(score: Optional[float]) -> str:
    if score is None:
        return "default"
    if score >= 0.90:
        return "high"
    if score >= 0.70:
        return "medium"
    return "low"


def _field(
    value: Any,
    score: Optional[float],
    force_low: bool = False,
    cap_medium: bool = False,
) -> Dict[str, Any]:
    effective_score = float(score) if score is not None else None
    if effective_score is not None:
        if force_low:
            effective_score = min(effective_score, 0.65)
        elif cap_medium:
            effective_score = min(effective_score, 0.85)
    level = "low" if force_low else confidence_level(effective_score)
    return {
        "value": value,
        "confidence": (
            round(effective_score, 3) if effective_score is not None else None
        ),
        "level": level,
    }


def _box_center(box: List[List[float]]) -> Tuple[float, float]:
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    return sum(xs) / 4.0, sum(ys) / 4.0


def _box_height(box: List[List[float]]) -> float:
    ys = [pt[1] for pt in box]
    return max(ys) - min(ys)


def _distance(c1: Tuple[float, float], c2: Tuple[float, float]) -> float:
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


def _clean_number(num_str: str) -> float:
    return float(num_str.replace(",", ""))


def _is_plausible_trip(cand: Dict[str, Any]) -> bool:
    return cand["value"] < 10000


def _is_merged_speedo_ticks(digits_only: str) -> bool:
    # Equal steps along the dial, including crossings from 90 to 100.
    for first in SPEEDO_TICKS - {0}:
        for step in (-20, -10, 10, 20):
            text = str(first)
            tick = first + step
            while tick in SPEEDO_TICKS and tick and len(text) < len(digits_only):
                text += str(tick)
                if text == digits_only:
                    return True
                tick += step
    return False


def _eligible(c, labels, dial, kmh_y, image):
    x, y, w, h = geometry(c)
    if c["from_trip_box"]:
        return False
    if c["from_odo_box"]:
        return True
    if c["is_decimal"] and not c.get("analog_tenths"):
        return False
    if not c["has_unit"] and dial:
        if kmh_y and y > kmh_y + h:
            return False
        if (
            image is not None
            and y > image.shape[0] * 0.76
            and h < image.shape[0] * 0.06
        ):
            return False
        if (
            c["digits"] == 4
            and c["raw"].isdigit()
            and 0 < int(c["raw"][0]) <= 6
            and int(c["raw"][1:]) >= 100
            and int(c["raw"][1:]) in SPEEDO_TICKS
        ):
            return False
    return c["digits"] >= 4 or (c["digits"] >= 3 and (labels or c["has_unit"]))


def _semantic_rank(c, labels):
    x, y, w, h = geometry(c)
    # ODO is often left of the reading, with the clock just below the label.
    affinity = max(
        (
            1
            / (
                1
                + abs(y - l["center"][1]) / max(l["height"], h)
                + abs(x - l["center"][0]) / max(3 * w, 1)
            )
            for l in labels
            if _distance(l["center"], c["center"]) <= max(250, 10 * l["height"])
        ),
        default=0,
    )
    return (
        c["from_odo_box"],
        c["has_unit"],
        c.get("analog_tenths", False),
        not c["suspected_noisy"],
        not c["suspected_overflow"],
        affinity + 0.25 * (5 <= c["digits"] <= 6) + 0.1 * c["confidence"],
    )


def _strip_leading_speedo_tick(digits_only: str) -> Optional[str]:
    """Splits merged '<speedo_tick><odometer>' tokens like '40313422' -> '313422'."""
    if len(digits_only) not in (7, 8):
        return None
    for prefix_len in (2, 3):
        if len(digits_only) - prefix_len not in (5, 6):
            continue
        prefix = int(digits_only[:prefix_len])
        rest = digits_only[prefix_len:]
        if prefix in SPEEDO_TICKS and prefix >= 10 and not rest.startswith("00"):
            return rest
    return None


def _drum_evidence(image, c, dial, labelled):
    if image is None:
        return dial or c["from_speedo_merge"] or not labelled
    core = _extract_wheel_core(image, c["box"], c["start_frac"])
    if core is None:
        return dial and not labelled
    g = cv2.cvtColor(core[0], cv2.COLOR_BGR2GRAY)
    base = g[:, : g.shape[1] * 4 // 5]
    end = g[:, g.shape[1] * 5 // 6 :]
    low, mid, high = np.percentile(base, [5, 50, 95])
    # Dark segments on a continuous light LCD are common even inside a speed dial.
    end_jump = float(np.median(end)) - mid
    if mid > 130 and mid - low > high - mid and abs(end_jump) < 30:
        return False
    if labelled and not c["from_speedo_merge"]:
        return False
    return bool(
        dial
        or c["from_speedo_merge"]
        or end_jump > 32
        or (high - mid > mid - low and mid < 100 and high - low > 65)
    )


def parse_odometer(
    detections: List[Dict[str, Any]],
    image_height: Optional[int] = None,
    image: Optional[Any] = None,
    evidence: Optional[dict] = None,
    drum_window: bool = False,
) -> Dict[str, Any]:
    unit_val: Optional[str] = None
    unit_conf: Optional[float] = None
    temp_val: Optional[str] = None
    temp_conf: Optional[float] = None

    odo_labels = []
    trip_labels = []
    numeric_candidates = []
    speedo_tick_count = 0
    kmh_y: Optional[float] = None

    for det in detections:
        raw_text = det["text"].strip()
        upper = raw_text.upper()
        center = _box_center(det["box"])
        height = _box_height(det["box"])
        conf = det["confidence"]

        if image_height and image_height > 0 and (center[1] / image_height) > 0.78:
            continue

        temp_match = TEMP_RE.match(raw_text)
        if temp_match:
            temp_val = f"{temp_match.group(1)}°{temp_match.group(2).upper()}"
            temp_conf = conf
            continue

        has_odo_kw = bool(ODO_KW_RE.search(upper))
        has_trip_kw = bool(TRIP_KW_RE.search(upper))
        trip_ab_match = TRIP_AB_RE.search(upper) if has_trip_kw else None
        trip_sub = trip_ab_match.group(1).upper() if trip_ab_match else None

        if TIME_RE.match(raw_text) or re.search(
            r"\d\s*:\s*\d|\b(?:GEAR|RANGE|FUEL|TEMP|MINDA|ABS|SERVICE|AM|PM)\b", upper
        ):
            continue
        compact = parse_reading(raw_text)
        if compact and compact["field"] == "odometer":
            has_odo_kw = True
            raw_text = "ODO " + compact["digits"] + (compact["unit"] or "")
        if not has_odo_kw and (
            "KM/H" in upper
            or "KMPH" in upper
            or "MPH" in upper
            or "RPM" in upper
            or "X1000" in upper
            or "RATIO" in upper
        ):
            if "KM/H" in upper or "KMPH" in upper or "MPH" in upper:
                kmh_y = center[1]
            continue
        if FUEL_ECON_RE.search(raw_text):
            continue

        digit_tokens = DIGIT_TOKEN_RE.findall(raw_text)
        if any(
            PHONE_10_RE.fullmatch(tok)
            or len(tok) > 8
            or (len(tok) == 8 and _strip_leading_speedo_tick(tok) is None)
            for tok in digit_tokens
        ):
            continue

        km_attached = KM_ATTACHED_RE.search(raw_text)
        if km_attached:
            found_unit = km_attached.group(2).lower()
            unit_val = "km" if found_unit == "km" else "miles"
            unit_conf = conf
        elif re.search(r"\bKM\b", upper):
            unit_val = "km"
            unit_conf = conf
        elif re.search(r"\b(MI|MILES)\b", upper):
            unit_val = "miles"
            unit_conf = conf

        if has_odo_kw:
            odo_labels.append(
                {
                    "text": raw_text,
                    "center": center,
                    "height": height,
                    "confidence": conf,
                }
            )
        if has_trip_kw:
            trip_labels.append(
                {
                    "text": raw_text,
                    "center": center,
                    "height": height,
                    "confidence": conf,
                    "sub": trip_sub,
                }
            )

        cleaned_alpha = re.sub(
            r"\b([AO0]D[O0]|TOTAL|TR[I1L]P(?:\s*[AB]|[AB12])?|KM|MI|MILES)\b", "", upper
        )
        has_stray_letters = bool(re.search(r"[A-Z]", cleaned_alpha))

        for n_str in NUMBER_RE.findall(raw_text):
            val = _clean_number(n_str)
            is_decimal = "." in n_str
            digits_only = n_str.replace(",", "").split(".")[0]
            from_speedo_merge = False
            start_frac = 0.0

            if (
                not is_decimal
                and not km_attached
                and not has_odo_kw
                and not has_trip_kw
                and len(digits_only) <= 3
                and int(val) in SPEEDO_TICKS
            ):
                speedo_tick_count += 1
                continue

            if not is_decimal and len(digits_only) in (7, 8):
                orig_digits_len = len(digits_only)
                unmerged = _strip_leading_speedo_tick(digits_only)
                if unmerged is not None:
                    start_frac = (orig_digits_len - len(unmerged)) / float(
                        orig_digits_len
                    )
                    n_str = unmerged
                    digits_only = unmerged
                    val = float(unmerged)
                    from_speedo_merge = True
                    speedo_tick_count += 1

            if not is_decimal and val < 10 and not (has_odo_kw or has_trip_kw):
                continue
            if is_decimal and val < 10 and not (has_odo_kw or has_trip_kw or km_attached):
                continue
            if len(digits_only) > 7 or val >= 10_000_000:
                continue
            if (
                not is_decimal
                and not km_attached
                and not has_odo_kw
                and _is_merged_speedo_ticks(digits_only)
            ):
                speedo_tick_count += 2
                continue

            suspected_clipped = (
                (not is_decimal) and digits_only.startswith("00") and val < 1000
                and not has_odo_kw and not has_trip_kw
            )
            suspected_overflow = (not is_decimal) and val >= 1_000_000
            suspected_noisy = (
                has_stray_letters and not has_odo_kw and not km_attached and conf < 0.90
            )

            numeric_candidates.append(
                {
                    "raw": n_str,
                    "value": val,
                    "digits": len(digits_only),
                    "is_decimal": is_decimal,
                    "has_unit": bool(km_attached),
                    "from_speedo_merge": from_speedo_merge,
                    "suspected_clipped": suspected_clipped,
                    "suspected_overflow": suspected_overflow,
                    "suspected_noisy": suspected_noisy,
                    "box": det["box"],
                    "start_frac": start_frac,
                    "decimal_status": None,
                    "decimal_confidence": None,
                    "decimal_reason": None,
                    "requires_review": False,
                    "center": center,
                    "confidence": conf,
                    "from_odo_box": has_odo_kw,
                    "from_trip_box": has_trip_kw,
                    "trip_sub": trip_sub,
                    "used": False,
                }
            )

    # Evaluate 6-digit mechanical odometer drums visually to distinguish tenths wheels vs whole-km drums
    is_analog_cluster = speedo_tick_count >= 3
    has_digital_decimal_trip = any(
        c["is_decimal"] and c["value"] < 10000 and not c["from_speedo_merge"]
        for c in numeric_candidates
    )
    for c in numeric_candidates:
        if c["is_decimal"] or c["digits"] != 6 or c["from_trip_box"]:
            continue
        eligible = drum_window or _drum_evidence(
            image,
            c,
            is_analog_cluster,
            bool(odo_labels or has_digital_decimal_trip or c["has_unit"]),
        )
        if not eligible:
            continue

        if image is not None:
            dw = analyze_decimal_wheel(
                image,
                c["box"],
                num_digits=6,
                start_frac=c.get("start_frac", 0.0),
                detections=detections,
            )
            c["decimal_status"] = dw["status"]
            c["decimal_confidence"] = dw["decimalConfidence"]
            c["decimal_reason"] = dw["reason"]
            if dw["status"] == "decimal":
                c["value"] = round(c["value"] / 10.0, 1)
                c["is_decimal"] = True
                c["analog_tenths"] = True
            elif dw["status"] == "ambiguous":
                c["requires_review"] = True
        elif c["from_speedo_merge"]:
            # Legacy no-image fallback for explicit speedo-merged mechanical drums (e.g. 40313422 -> 31342.2)
            c["value"] = round(c["value"] / 10.0, 1)
            c["is_decimal"] = True
            c["analog_tenths"] = True
            c["decimal_status"] = "decimal"
        elif is_analog_cluster and not odo_labels:
            # No image available to visually verify mechanical decimal wheel; require review instead of guessing /10
            c["decimal_status"] = "ambiguous"
            c["decimal_confidence"] = 0.50
            c["decimal_reason"] = "no_image_for_mechanical_wheel_verification"
            c["requires_review"] = True

    odo_pick: Optional[Dict[str, Any]] = None
    trip_pick: Optional[Dict[str, Any]] = None

    eligible = [
        c
        for c in numeric_candidates
        if _eligible(c, odo_labels, is_analog_cluster, kmh_y, image)
    ]
    if odo_labels and eligible:
        odo_pick = max(eligible, key=lambda c: _semantic_rank(c, odo_labels))
        odo_pick["used"] = True

    unused_trip_pool = [
        c
        for c in numeric_candidates
        if not c["used"] and _is_plausible_trip(c) and not c.get("analog_tenths")
    ]
    trip_a_pick: Optional[Dict[str, Any]] = None
    trip_b_pick: Optional[Dict[str, Any]] = None

    def _pick_trip_for_label(
        lbl: Dict[str, Any], pool: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        sub = lbl.get("sub")
        inline_match = next(
            (
                c
                for c in pool
                if not c["used"]
                and c["from_trip_box"]
                and c.get("trip_sub") == sub
                and _distance(lbl["center"], c["center"]) < 1.0
            ),
            None,
        )
        if inline_match:
            inline_match["used"] = True
            return inline_match
        max_dist = max(lbl["height"] * 12, 300.0)

        max_vertical_dist = lbl["height"] * 2.5

        nearby = [
            c
            for c in pool
            if not c["used"]
            and _distance(lbl["center"], c["center"]) <= max_dist
            and abs(lbl["center"][1] - c["center"][1]) <= max_vertical_dist
        ]
        if nearby:
            pick = min(
                nearby,
                key=lambda c: (
                    not c["is_decimal"],
                    _distance(lbl["center"], c["center"]),
                ),
            )
            pick["used"] = True
            return pick
        return None

    if trip_labels and unused_trip_pool:
        for lbl in trip_labels:
            picked = _pick_trip_for_label(lbl, unused_trip_pool)
            if not picked:
                continue
            if lbl.get("sub") == "A" and trip_a_pick is None:
                trip_a_pick = picked
            elif lbl.get("sub") == "B" and trip_b_pick is None:
                trip_b_pick = picked
            if trip_pick is None:
                trip_pick = picked

    remaining = [c for c in numeric_candidates if not c["used"]]

    if odo_pick is None and remaining:
        plausible_odos = [c for c in eligible if not c["used"]]
        if plausible_odos:
            odo_pick = max(plausible_odos, key=lambda c: _semantic_rank(c, odo_labels))
            odo_pick["used"] = True
            remaining = [c for c in remaining if not c["used"]]

    if trip_pick is None and remaining:
        decimals = [
            c
            for c in remaining
            if c["is_decimal"] and not c.get("analog_tenths") and c["value"] < 10000
        ]
        if decimals:
            trip_pick = max(decimals, key=lambda c: (c["has_unit"], c["value"]))

    def _format_num(pick: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not pick:
            return None
        val = int(pick["value"]) if pick["value"].is_integer() else pick["value"]
        ocr_conf = float(pick["confidence"])
        dec_conf = pick.get("decimal_confidence")
        dec_status = pick.get("decimal_status")
        req_review = bool(pick.get("requires_review", False))
        eff_conf = min(ocr_conf, float(dec_conf)) if dec_conf is not None else ocr_conf
        force_low = bool(
            pick["suspected_clipped"] or pick["suspected_noisy"] or req_review
        )
        out = _field(
            val,
            eff_conf,
            force_low=force_low,
            cap_medium=pick["suspected_overflow"],
        )
        physical = pick['raw'].replace(',', '')
        if pick.get('analog_tenths') and '.' not in physical:
            physical = physical[:-1] + '.' + physical[-1:]
        if re.fullmatch(r'\d+(?:\.\d+)?', physical):
            out['digits'] = physical
            out['decimalPosition'] = len(physical.split('.')[0])
        out["ocrConfidence"] = round(ocr_conf, 3)
        if dec_conf is not None:
            out["decimalPlacementConfidence"] = round(float(dec_conf), 3)
        if dec_status is not None:
            out["decimalStatus"] = dec_status
        if force_low:
            out["requiresReview"] = True
        elif dec_status is not None:
            out["requiresReview"] = out.get("level") != "high"
        return out

    result: Dict[str, Any] = {
        "odometer": _format_num(odo_pick),
        "trip": _format_num(trip_pick),
        "unit": {**_field(unit_val or "km", unit_conf), 'source': 'observed' if unit_val else 'defaulted'},
        "_clipped": bool(odo_pick and odo_pick["suspected_clipped"]),
    }
    if trip_a_pick is not None:
        result["tripA"] = _format_num(trip_a_pick)
    if trip_b_pick is not None:
        result["tripB"] = _format_num(trip_b_pick)
    if temp_val is not None:
        result["temperature"] = _field(temp_val, temp_conf)

    if evidence is not None:
        evidence.update(
            pick=odo_pick,
            candidates=numeric_candidates,
            labels=odo_labels,
            dial=is_analog_cluster,
            eligible=eligible,
        )
    return result
