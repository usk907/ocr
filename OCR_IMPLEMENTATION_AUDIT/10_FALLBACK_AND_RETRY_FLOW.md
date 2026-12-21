# Fallback and retry

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

Default order: up to four full cardinal OCR → chosen orientation adaptive enhancement if level not high or strength<1.4 → one center estimated deskew if still not high or strength<1.3 → choose → region trials, km-window recovery, short-drum retry if not high / strength<1.5 / analog tenths / clipped / short / conflicting → optional experimental selection and targeted recovery (caught errors preserve baseline) → evidence validate → cropped recovery if no value, low or confidence<.70 → shadow diagnostics if enabled → return.

Initial full/enhanced/deskew work is 1–6 full OCR calls before region work; actual typical counts require logs. Recognition-only batches contain multiple images and must not be counted as one OCR image. V2 orientation 1–4 + enhancement1 + high-resolution≤2 + detector crops≤4 + targeted≤2 + center≤1 + analog≤6 gives a structural upper bound of 20 OCR calls, excluding internal library retries; sufficient() and analog checks reduce work. No global default inference timeout/retry budget is established.

Optional additional recovery defaults: 2.8-second cooperative budget,18 OCR images, routing quotas; individual blocking inference may exceed time budget. Model/load/inference exceptions have path-specific handling: optional detector failures are caught; global RapidOCR init and ordinary run_ocr exceptions are not universally caught and can surface as server errors. There is no demonstrated GPU-to-CPU exception retry in main; VisionState explicitly requests CPU.

Cropped recovery needs detection≥.80, recognition≥.85 and≥2 agreeing variants; conflicting alternative≥.90 rejects. Final cropped confidence≤.89. Failure returns None to baseline. No recursive unlimited retry is evident in reviewed path.


analysis/cropped_odometer.py:322-389
```python
def agreed_numeric_reading(
    readings,
    mechanical_decimal=False,
):
    votes = {}

    for text, confidence in readings:
        text = str(text).strip()
        confidence = float(confidence)

        if confidence < MIN_RECOGNITION_CONFIDENCE:
            continue

        # Normalize grouped numeric text.
        if re.fullmatch(
            r"\d{1,3}\s+\d{3}",
            text,
        ):
            text = re.sub(r"\s+", "", text)

        if mechanical_decimal:

            # Remove a misplaced decimal only when
            # a separate tenths wheel is supported.
            if re.fullmatch(
                r"\d\.\d{3,5}",
                text,
            ):
                text = text.replace(".", "")

            if not re.fullmatch(
                r"\d{4,7}",
                text,
            ):
                continue

        else:

            # Preserve explicit decimal points.
            if not re.fullmatch(
                r"\d{3,7}(?:\.\d)?",
                text,
            ):
                continue

        votes.setdefault(
            text,
            [],
        ).append(confidence)

    agreed = [
        (text, scores) for text, scores in votes.items() if len(scores) >= MIN_AGREEMENT
    ]

    if len(agreed) != 1:
        return None

    text, scores = agreed[0]

    # Reject conflicting high-confidence readings.
    for alternative, alternative_scores in votes.items():
        if alternative != text and max(alternative_scores) >= 0.90:
            return None

    return {
        "text": text,
        "confidence": min(scores),
    }
```


analysis/additional_recovery/dispatcher.py:117-317
```python
def run_additional_recovery(
    img: np.ndarray,
    detections: List[Dict[str, Any]],
    extracted: Dict[str, Any],
    pass_used: str,
    lighting: str,
    run_ocr_fn: Callable[[np.ndarray], List[Dict[str, Any]]],
    recognize_txt_fn: Any,
    source_frames: Optional[Callable[[int], np.ndarray]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    """Run bounded additive recovery when enabled or in shadow mode."""
    enabled = is_additional_recovery_enabled()
    shadow = is_additional_recovery_shadow()
    if not (enabled or shadow):
        return detections, extracted, pass_used

    t0 = time.perf_counter()
    budget_sec = float(os.getenv("OCR_ADDITIONAL_RECOVERY_BUDGET_SEC", "2.8"))
    max_ocr_calls = int(os.getenv("OCR_ADDITIONAL_RECOVERY_MAX_OCR_CALLS", "18"))
    call_counter = {"count": 0}
    stage_counter = {"digital": 0, "mechanical": 0}

    def budget_ok() -> bool:
        return (time.perf_counter() - t0) < budget_sec and call_counter["count"] < max_ocr_calls

    def tracked_run_ocr(frame: np.ndarray) -> List[Dict[str, Any]]:
        if not budget_ok():
            return []
        call_counter["count"] += 1
        return run_ocr_fn(frame)

    def tracked_rec_txt(imgs: List[np.ndarray]) -> Any:
        if not budget_ok():
            class _Empty:
                txts = []
                scores = []
            return _Empty()
        call_counter["count"] += len(imgs)
        return recognize_txt_fn(imgs)

    eligible, elig_reasons = assess_recovery_eligibility(detections, extracted, pass_used, img.shape)
    if not eligible:
        _set_audit({
            "triggered": False,
            "reasons": [],
            "decision": "skip_not_eligible",
            "applied": False,
            "shadow": shadow and not enabled,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        return detections, extracted, pass_used

    # Build lightweight oriented views reusing native/resized frames safely
    oriented_frames: Dict[int, np.ndarray] = {}
    for ori in (0, 1, 2, 3):
        oriented_frames[ori] = rotate_image_by_code(img, ori)

    chosen_ori = _infer_ori_from_pass_name(pass_used)
    cached_dets: Dict[int, List[Dict[str, Any]]] = {}
    if "region" not in str(pass_used) and "deskew" not in str(pass_used):
        cached_dets[chosen_ori] = detections

    cached_dets, ranked_oris = best_upright_orientation_scores(oriented_frames, tracked_run_ocr, cached_dets)
    chosen_score = orientation_landmark_score(cached_dets.get(chosen_ori, detections), oriented_frames[chosen_ori].shape[0])
    top_ori = ranked_oris[0]
    top_score = orientation_landmark_score(cached_dets[top_ori], oriented_frames[top_ori].shape[0])

    # Cross-orientation clock & upside-down checks on existing baseline
    orig_odo = extracted.get("odometer") if isinstance(extracted.get("odometer"), dict) else None
    orig_raw = str(orig_odo.get("value")).replace(".", "") if orig_odo and orig_odo.get("value") is not None else ""
    all_clocks: List[Dict[str, Any]] = []
    for ori_k, ori_dets in cached_dets.items():
        all_clocks.extend(detect_clocks_in_detections(ori_dets, oriented_frames[ori_k].shape[:2], ori_idx=ori_k, orig_shape=img.shape))
    baseline_is_clock = bool(orig_odo and candidate_is_clock_like(orig_odo, orig_raw, detections, all_clocks))
    baseline_upside_down = bool(
        orig_odo
        and top_ori != chosen_ori
        and top_score >= chosen_score + 1.5
        and abs(top_ori - chosen_ori) in (1, 2, 3)
    )

    display_type = classify_odometer_display(oriented_frames.get(chosen_ori, img), detections, extracted)
    # Stage quotas keep either method from starving the other. Unknown displays
    # get equal shares; a strong display cue prioritizes its corresponding path.
    total_budget = max_ocr_calls
    if display_type == DisplayType.MECHANICAL:
        quotas = {"mechanical": max(1, int(total_budget * 0.65)), "digital": max(1, total_budget - int(total_budget * 0.65))}
    elif display_type == DisplayType.DIGITAL:
        quotas = {"digital": max(1, int(total_budget * 0.65)), "mechanical": max(1, total_budget - int(total_budget * 0.65))}
    else:
        quotas = {"digital": max(1, total_budget // 2), "mechanical": max(1, total_budget - total_budget // 2)}

    active_stage = {"name": None}
    def stage_budget_ok():
        name = active_stage["name"]
        return budget_ok() and name is not None and stage_counter[name] < quotas[name]

    def stage_run_ocr(frame):
        if not stage_budget_ok():
            return []
        stage_counter[active_stage["name"]] += 1
        return tracked_run_ocr(frame)

    def stage_rec_txt(imgs):
        if not stage_budget_ok() or stage_counter[active_stage["name"]] + len(imgs) > quotas[active_stage["name"]]:
            class _Empty:
                txts = []
                scores = []
            return _Empty()
        stage_counter[active_stage["name"]] += len(imgs)
        return tracked_rec_txt(imgs)

    candidates: List[Dict[str, Any]] = []
    try:
        if budget_ok() and display_type != DisplayType.MECHANICAL:
            active_stage["name"] = "digital"
            candidates.extend(
                recover_digital_candidates(
                    oriented_frames, img.shape, cached_dets, ranked_oris, stage_run_ocr, stage_budget_ok
                )
            )
        if budget_ok() and display_type != DisplayType.DIGITAL:
            active_stage["name"] = "mechanical"
            candidates.extend(
                recover_mechanical_candidates(
                    oriented_frames, img.shape, cached_dets, ranked_oris, stage_run_ocr, stage_rec_txt, stage_budget_ok
                )
            )
        # If a confident route's preferred method found no usable candidate,
        # spend its reserved remainder on the alternate bounded method.
        if not candidates and budget_ok():
            active_stage["name"] = "mechanical" if display_type == DisplayType.DIGITAL else "digital"
            if active_stage["name"] == "mechanical":
                candidates.extend(recover_mechanical_candidates(oriented_frames, img.shape, cached_dets, ranked_oris, stage_run_ocr, stage_rec_txt, stage_budget_ok))
            else:
                candidates.extend(recover_digital_candidates(oriented_frames, img.shape, cached_dets, ranked_oris, stage_run_ocr, stage_budget_ok))
    except Exception as exc:
        _set_audit({
            "triggered": True,
            "reasons": elig_reasons,
            "decision": "exception_fallback",
            "error": f"{type(exc).__name__}: {exc}",
            "applied": False,
            "shadow": shadow and not enabled,
            "ocr_calls": call_counter["count"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        return detections, extracted, pass_used

    gate = verify_and_select_replacement(
        candidates, extracted, detections, pass_used, elig_reasons, baseline_is_clock, baseline_upside_down
    )

    audit = {
        "triggered": True,
        "reasons": elig_reasons,
        "baseline_value": orig_odo.get("value") if orig_odo else None,
        "baseline_is_clock": baseline_is_clock,
        "baseline_upside_down": baseline_upside_down,
        "decision": gate["decision"],
        "gate_reason": gate["reason"],
        "proposed_value": (gate.get("proposed") or {}).get("value"),
        "proposed_source": (gate.get("proposed") or {}).get("source"),
        "proposed_conf": (gate.get("proposed") or {}).get("confidence"),
        "proposed_decimal_status": (gate.get("proposed") or {}).get("decimal_status"),
        "candidates_considered": gate.get("candidates_considered", 0),
        "ocr_calls": call_counter["count"],
        "display_type": display_type.value,
        "stage_ocr_calls": dict(stage_counter),
        "stage_quotas": quotas,
        "budget_exhausted": not budget_ok(),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "applied": False,
        "shadow": shadow and not enabled,
    }

    if not enabled:
        print(f"[OCR-ADD-REC-SHADOW] decision={gate['decision']} proposed={audit['proposed_value']} reason={gate['reason']}", flush=True)
        _set_audit(audit)
        return detections, extracted, pass_used

    if gate["decision"] == "replace_baseline" and gate.get("proposed"):
        new_extracted = _build_recovered_extracted(extracted, gate["proposed"])
        audit["applied"] = True
        _set_audit(audit)
        new_pass = f"{pass_used}+addrec_{gate['proposed']['source']}"
        new_dets = list(detections) + [{
            "text": str(gate["proposed"]["value"]),
            "confidence": float(gate["proposed"]["ocr_confidence"]),
            "box": gate["proposed"].get("orig_box") or [[0, 0], [10, 0], [10, 10], [0, 10]],
        }]
        return new_dets, new_extracted, new_pass

    if gate["decision"] == "clear_false_baseline":
        new_extracted = dict(extracted, odometer=None)
        audit["applied"] = True
        _set_audit(audit)
        return detections, new_extracted, f"{pass_used}+addrec_cleared"

    _set_audit(audit)
    return detections, extracted, pass_used
```


Default bounded-work detail (reliability.py:333-858; cropped_odometer.py:651-841): region proposals max3 with up to4 variants each (12 recognition images); km-anchor tries2 crops with2 variants (4); short-drum visits at most4 full trials with2 variants (8); cropped fallback main3 plus optional decimal digit3 (6). Together with at most6 full text-detection/OCR calls, this is a conservative structural ceiling of36 submitted image frames for reviewed default branches, excluding internal OCR text-line batches and optional experimental/additional recovery. Typical counts are unknown. Cropped mechanical integers are explicitly rejected without complete-wheel verification; a separate visible decimal wheel can reconstruct main digits plus tenths.
