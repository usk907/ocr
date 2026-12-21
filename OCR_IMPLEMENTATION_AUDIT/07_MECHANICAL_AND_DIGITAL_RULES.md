# Mechanical and digital rules

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

Mechanical default logic recognizes a full number with RapidOCR, then analyzes the last wheel for decimal placement. It rectifies the wheel core; compares shared-threshold polarity, bright fraction, LAB chroma, background/quantile shifts, ink height/center, adjacent wheel steps and explicit tenths cue. It distinguishes decimal / whole / ambiguous; ambiguous scale caps confidence and causes redo in the API. This is not a generic transitional-digit decoder.

VisionState wheels-v3 is a supporting opt-in wheel-state model: 5–6 mechanically eligible digits, up to three cached calls; cell tensor grayscale via channel minimum, bilinear 32×48, context 64×48, 1% autocontrast, /255. CPU session 2 intra/1 inter threads; artifact hash checked; 100 phase positions via argmax/10, round nearest integer modulo ten. Probabilities are also summed into digit identities, margins and alternatives. This constitutes fractional wheel-state handling in optional code; no carry-aware temporal reconstruction can be inferred. wheels-v1/v2 are experimental artifacts.

Digital default recognition also uses RapidOCR. Labels ODO/TOTAL/TRIP, unit evidence and exclusion regexes distinguish readings. There is no default dedicated LCD/LED or per-color recognition model established. Additional digital recovery and display classification are opt-in; image variants and seven-segment/template reconstruction in visual/adaptive modules must not be advertised as unconditional production logic. Unknown/ambiguous observations are retained for review or rejected rather than assigned a supported color/segment capability.


analysis/decimal_wheel.py:154-371
```python
def analyze_decimal_wheel(
    image: Optional[np.ndarray],
    box: Optional[List[List[float]]],
    num_digits: int = 6,
    start_frac: float = 0.0,
    detections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Classify whether the final wheel of an N-digit mechanical drum is a tenths wheel.

    Returns dict with keys:
      - status: 'decimal' | 'whole' | 'ambiguous'
      - hasDecimalWheel: bool
      - decimalConfidence: float (0.0..0.99)
      - decimalScore: float
      - features: diagnostic dict
      - reason: str
    """
    if image is None or box is None or num_digits < 4:
        return {
            "status": "ambiguous",
            "hasDecimalWheel": False,
            "decimalConfidence": 0.45,
            "decimalScore": 0.0,
            "features": {},
            "reason": "no_visual_image_for_wheel_verification",
        }

    extracted = _extract_wheel_core(image, box, start_frac=start_frac)
    if extracted is None:
        return {
            "status": "ambiguous",
            "hasDecimalWheel": False,
            "decimalConfidence": 0.45,
            "decimalScore": 0.0,
            "features": {},
            "reason": "wheel_crop_too_small",
        }

    core, raw_w, raw_h = extracted
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB).astype(np.float32)

    dyn_range = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_frac = float((gray >= 248).mean())
    chroma = float(np.linalg.norm(lab[:, :, 1:] - 128.0, axis=2).mean())
    is_grayscale = chroma < 3.5

    if dyn_range < 20.0 or glare_frac >= 0.45 or lap_var < 12.0:
        return {
            "status": "ambiguous",
            "hasDecimalWheel": False,
            "decimalConfidence": 0.48,
            "decimalScore": 0.0,
            "features": {
                "dynamicRange": round(dyn_range, 1),
                "laplacianVar": round(lap_var, 1),
                "glareFrac": round(glare_frac, 3),
                "isGrayscale": is_grayscale,
            },
            "reason": "degraded_wheel_image_quality",
        }

    cw = core.shape[1]
    ref_end = max(1, int(cw * (num_digits - 1) / num_digits))
    ref_thresh, _ = cv2.threshold(gray[:, :ref_end], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cells: List[Dict[str, Any]] = []
    for i in range(num_digits):
        x1 = int(round(i * cw / num_digits))
        x2 = int(round((i + 1) * cw / num_digits))
        pad = max(1, int((x2 - x1) * 0.12))
        cx1 = min(x2 - 2, x1 + pad)
        cx2 = max(cx1 + 2, x2 - pad)
        cells.append(_cell_stats(gray[:, cx1:cx2], lab[:, cx1:cx2], ref_thresh=float(ref_thresh)))

    ref = cells[:-1]
    last = cells[-1]

    med_hi = float(np.median([c["hi_frac"] for c in ref]))
    med_bg = float(np.median([c["bg_l"] for c in ref]))
    med_p25 = float(np.median([c["p25"] for c in ref]))
    med_p50 = float(np.median([c["p50"] for c in ref]))
    med_p75 = float(np.median([c["p75"] for c in ref]))
    med_ab = np.median([c["bg_ab"] for c in ref], axis=0)
    med_ink_h = float(np.median([c["ink_h_frac"] for c in ref]))
    med_ink_cy = float(np.median([c["ink_cy_frac"] for c in ref]))

    hi_jump = last["hi_frac"] - med_hi
    bg_jump = last["bg_l"] - med_bg
    p25_jump = last["p25"] - med_p25
    p50_jump = last["p50"] - med_p50
    p75_jump = last["p75"] - med_p75
    ab_dist = float(np.linalg.norm(last["bg_ab"] - med_ab))

    ref_bright_majority = med_hi >= 0.62
    last_bright_majority = last["hi_frac"] >= 0.60 or (
        last["hi_frac"] >= 0.48 and bg_jump >= 80.0 and p50_jump >= 60.0
    )
    polarity_flipped = (
        (
            not ref_bright_majority
            and last_bright_majority
            and hi_jump >= 0.17
            and (p25_jump >= 35.0 or bg_jump >= 24.0 or (p50_jump >= 24.0 and p75_jump >= 24.0))
        )
        or (ref_bright_majority and last["hi_frac"] <= 0.42 and hi_jump <= -0.22 and bg_jump <= -24.0)
    )

    ref_steps = [abs(ref[i + 1]["p50"] - ref[i]["p50"]) for i in range(len(ref) - 1)]
    last_step = abs(last["p50"] - ref[-1]["p50"])
    med_step = float(np.median(ref_steps)) if ref_steps else 10.0
    step_ratio = last_step / max(10.0, med_step)

    # Guard against specular glare washout masquerading as a bright decimal wheel.
    if last["glare_frac"] > 0.35 and last["contrast"] < 28.0:
        return {
            "status": "ambiguous",
            "hasDecimalWheel": False,
            "decimalConfidence": 0.50,
            "decimalScore": 0.0,
            "features": {
                "lastGlareFrac": round(last["glare_frac"], 3),
                "lastContrast": round(last["contrast"], 1),
                "isGrayscale": is_grayscale,
            },
            "reason": "glare_occlusion_on_final_wheel",
        }

    norm_scale = max(45.0, dyn_range)
    p25_norm = abs(p25_jump) / norm_scale
    p75_norm = abs(p75_jump) / norm_scale

    # Combine multi-feature evidence into a normalized score in [0, 1].
    score = 0.0
    if polarity_flipped:
        score += 0.36
    if abs(hi_jump) >= 0.15:
        score += min(0.28, (abs(hi_jump) - 0.10) * 0.75)
    if (p25_norm >= 0.18 and p75_norm >= 0.18) or (
        (p25_norm >= 0.18 or p75_norm >= 0.18) and abs(p50_jump) >= 18.0
    ):
        score += min(0.24, max(p25_norm, p75_norm) * 0.55)
    if abs(bg_jump) >= 24.0:
        score += min(0.20, abs(bg_jump) / 140.0)
    if not is_grayscale and ab_dist >= 7.5:
        score += min(0.16, (ab_dist - 5.0) / 45.0)
    if step_ratio >= 1.8 and last_step >= 20.0:
        score += 0.08
    if abs(last["ink_h_frac"] - med_ink_h) >= 0.22 or abs(last["ink_cy_frac"] - med_ink_cy) >= 0.14:
        score += 0.06
    explicit_cue = _check_explicit_tenths_cue(box, detections)
    if explicit_cue:
        score += 0.18

    # Require combined evidence rather than mild uneven lighting or a single weak cue.
    structural_luma_support = (
        polarity_flipped
        or (
            abs(hi_jump) >= 0.22
            and (
                abs(bg_jump) >= 24.0
                or abs(p50_jump) >= 24.0
                or (p25_norm >= 0.25 and p75_norm >= 0.18)
            )
        )
        or (abs(bg_jump) >= 35.0 and abs(p50_jump) >= 25.0)
    )
    has_sufficient_contrast = last["contrast"] >= 18.0

    features = {
        "refHiFrac": round(med_hi, 3),
        "lastHiFrac": round(last["hi_frac"], 3),
        "hiJump": round(hi_jump, 3),
        "polarityFlipped": polarity_flipped,
        "bgJump": round(bg_jump, 1),
        "p25Jump": round(p25_jump, 1),
        "p50Jump": round(p50_jump, 1),
        "p75Jump": round(p75_jump, 1),
        "chromaDiffAB": round(ab_dist, 1),
        "stepRatio": round(step_ratio, 2),
        "dynamicRange": round(dyn_range, 1),
        "laplacianVar": round(lap_var, 1),
        "isGrayscale": is_grayscale,
        "explicitCue": explicit_cue,
        "rawSize": [raw_w, raw_h],
    }

    if score >= 0.45 and structural_luma_support and has_sufficient_contrast:
        conf = round(min(0.97, 0.84 + 0.25 * (score - 0.45)), 3)
        return {
            "status": "decimal",
            "hasDecimalWheel": True,
            "decimalConfidence": conf,
            "decimalScore": round(score, 3),
            "features": features,
            "reason": "visual_decimal_wheel_detected",
        }

    if score <= 0.22 and not polarity_flipped and abs(hi_jump) < 0.14 and abs(bg_jump) <= 18.0 and abs(p50_jump) <= 18.0:
        conf = round(min(0.96, 0.87 + 0.40 * (0.22 - score)), 3)
        return {
            "status": "whole",
            "hasDecimalWheel": False,
            "decimalConfidence": conf,
            "decimalScore": round(score, 3),
            "features": features,
            "reason": "uniform_whole_km_wheels",
        }

    return {
        "status": "ambiguous",
        "hasDecimalWheel": False,
        "decimalConfidence": round(max(0.40, min(0.64, 0.64 - abs(score - 0.34))), 3),
        "decimalScore": round(score, 3),
        "features": features,
        "reason": "uncertain_final_wheel_differentiation",
    }
```


analysis/supporting_wheels.py:33-81
```python
def supporting_wheels(crop, digit_count, mechanical=False, cache=None):
    """Return competing wheel positions with bounded work and isolated failures."""
    if not mechanical or not 5 <= digit_count <= 6:
        return {"status": "ineligible"}
    cache = {} if cache is None else cache
    if crop is None or crop.size == 0:
        return {"status": "missing_crop"}
    key = ("visionstate-v3", hashlib.sha256(np.ascontiguousarray(crop).tobytes()).digest(), digit_count)
    if key in cache:
        return dict(cache[key], cacheHit=True)
    if cache.get("_wheel_calls", 0) >= 3:
        return {"status": "budget_exhausted"}
    cache["_wheel_calls"] = cache.get("_wheel_calls", 0) + 1
    try:
        from analysis.adaptive_reconstruction import _layout
        cells, panel = _layout(crop, digit_count)
        if cells is None or any(shape is None for _, _, shape in cells):
            return {"status": "incomplete"}
        _, top, _, bottom = panel
        inputs = {"cells": np.asarray([_tensor(crop[top:bottom, left:right], 32)
                                      for left, right, _ in cells])}
        context = []
        for left, right, _ in cells:
            a, b = left - (right-left)//2, right + (right-left)//2
            frame = crop[top:bottom, max(0, a):min(crop.shape[1], b)]
            frame = cv2.copyMakeBorder(frame, 0, 0, max(0, -a), max(0, b-crop.shape[1]),
                                       cv2.BORDER_REPLICATE)
            context.append(_tensor(frame, 64))
        inputs["context"] = np.asarray(context)
        start = time.perf_counter()
        logits = wheel_session().run(None, inputs)[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores = exp / exp.sum(axis=1, keepdims=True)
        positions = scores.argmax(axis=1) / 10
        identities = (np.floor(np.arange(100) / 10 + .5).astype(int) % 10)
        digit_scores = np.stack([scores[:, identities == digit].sum(axis=1) for digit in range(10)], axis=1)
        sorted_scores = np.sort(digit_scores, axis=1)
        result = {"status": "ok", "digits": "".join(str(int(np.floor(v+.5)) % 10) for v in positions),
                  "positions": positions.tolist(), "peaks": scores.max(axis=1).tolist(),
                  "seconds": time.perf_counter()-start, "cacheHit": False,
                  "weightSha256": WEIGHT_SHA256, "panel": panel,
                  "boundaries": [cells[0][0]] + [right for _, right, _ in cells],
                  "digitSupport": digit_scores.max(axis=1).tolist(),
                  "digitMargins": (sorted_scores[:, -1] - sorted_scores[:, -2]).tolist(),
                  "alternatives": [np.argsort(p)[-3:][::-1].tolist() for p in scores]}
        cache[key] = result
        return result
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
```


analysis/additional_recovery/display_type.py:16-64
```python
def classify_odometer_display(image, detections, extracted=None):
    """Classify the odometer window, never the surrounding speedometer dial.

    Only strong window-specific cues produce a type. Ambiguous instrument
    clusters deliberately return UNKNOWN so both bounded methods can run.
    """
    extracted = extracted or {}
    numeric = [d for d in (detections or []) if re.search(r"\d", str(d.get("text", "")))]
    if not numeric or image is None:
        return DisplayType.UNKNOWN
    h, w = image.shape[:2]
    # Choose likely distance token by numeric length and confidence; short tick
    # labels from a speedometer are excluded from display morphology analysis.
    candidates = [d for d in numeric if len(re.sub(r"\D", "", str(d.get("text", "")))) >= 4]
    if not candidates:
        return DisplayType.UNKNOWN
    d = max(candidates, key=lambda x: (len(re.sub(r"\D", "", str(x.get("text", "")))), float(x.get("confidence", 0))))
    box = np.asarray(d.get("box", []), dtype=np.float32)
    if box.shape != (4, 2):
        return DisplayType.UNKNOWN
    x1, y1 = np.floor(box.min(axis=0)).astype(int)
    x2, y2 = np.ceil(box.max(axis=0)).astype(int)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 12 or y2 - y1 < 8:
        return DisplayType.UNKNOWN
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # LCD windows are commonly low-texture background with crisp, repeated
    # glyph strokes. Mechanical wheels show per-column illumination/seams;
    # require several strong internal vertical transitions before routing.
    col = gray.astype(np.float32).mean(axis=0)
    if col.size < 16:
        return DisplayType.UNKNOWN
    grad = np.abs(np.diff(cv2.GaussianBlur(col.reshape(1, -1), (1, 5), 0).ravel()))
    threshold = max(12.0, float(np.percentile(grad, 85)) * 0.8)
    seams = int(np.count_nonzero(grad > threshold))
    # A labelled visual decimal-wheel cue is specific enough to prioritize drums.
    odo = extracted.get("odometer") if isinstance(extracted, dict) else None
    if isinstance(odo, dict) and odo.get("decimalStatus") == "decimal" and float(odo.get("decimalPlacementConfidence") or 0) >= 0.85:
        return DisplayType.MECHANICAL
    if seams >= max(3, round(crop.shape[1] * 0.035)):
        return DisplayType.MECHANICAL
    # Without wheel seams, a readable multi-digit token in an enclosed narrow
    # region supports digital; the surrounding analog dial is never consulted.
    aspect = crop.shape[1] / max(crop.shape[0], 1)
    if aspect >= 1.35:
        return DisplayType.DIGITAL
    return DisplayType.UNKNOWN
```
