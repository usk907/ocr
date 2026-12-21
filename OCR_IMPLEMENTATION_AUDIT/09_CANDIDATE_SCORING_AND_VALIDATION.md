# Candidate scores and validation

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

Default parser rejects trip-box readings as odometer; explicit ODO wins eligibility; non-mechanical decimal candidates are excluded. Unlabelled dial readings below km/h or small lower dashboard readings are excluded; ≥4 digits, or ≥3 with label/unit, required. Lexicographic semantic rank: inline ODO, unit, analog tenths, not noisy, not overflow, then label affinity +.25 for 5–6 digits +.1 OCR confidence. Label affinity is reciprocal of normalized horizontal/vertical distance, within max(250,10×label height). It is not largest-number selection.

Trial strength and choose are reproduced below exactly. Adaptive and full share a support group; repeated orientations do not become independent families. Final evidence confidence is the minimum of parser score, OCR, display, selection, completeness, decimal placement and consistency. Levels high≥.90, medium≥.70. Parser force-low ceiling .65; overflow ceiling .85. Region recovery can cap at .65 or .79. These are heuristic scores, not calibrated correctness probabilities.

V2 initial score = clamp(.40 recognition + .15 min(passes,3) + .20 labelled + .08 unit −.15 conflict,0,.99). Distance evidence = clamp(.30 mean OCR +.25 min(count/3,1)+.15 agreement+.08 display+.10 labelled+.02 unit+.05 alignment−.20 conflict,0,.99). Alignment compares whole OCR-box axes within 15°, not digits. Later refinement can change scores (including analog promotion ≥.92 and decimal ceilings), so the initial formula is not the final returned confidence. Full refinement and finalization are reproduced below. Different displays and unresolved conflicts can prevent confirmation despite high OCR.

No global letter-to-digit O/I/S/B/Z/G substitution is established in default numeric parsing. O/0 and I/1/L variants appear in label regexes. Commas are removed; numeric float parsing loses leading zeros; decimals may be visually reconstructed for mechanical wheels. Units km/mi are identified without distance conversion. Default parser defaults unit to km; dashboard.parse_reading preserves absent unit as None: conflicting policy across endpoints.


analysis/reliability.py:48-73
```python
    def strength(self):
        c = self.pick
        if not c:
            return -1
        _, _, w, h = geometry(c)
        label = c["from_odo_box"] or bool(self.evidence["labels"])
        return (
            self.odo["ocrConfidence"]
            + 0.40 * bool(self.evidence.get("km_anchor", False))
            + 0.32 * label
            + 0.18 * c["has_unit"]
            + 0.10 * (self.family == "adaptive" and c.get("analog_tenths", False))
            + 0.15 * (self.family == "region" and c["digits"] == 6)
            + 0.13
            * (
                self.evidence["dial"]
                and c["digits"] == 6
                and not c.get("analog_tenths")
            )
            + 0.24 * (5 <= c["digits"] <= 6)
            + 0.12 * (w > 1.5 * h)
            + 0.32 * bool(c.get("analog_tenths"))
            - 0.32 * c["suspected_noisy"]
            - 0.45 * c["suspected_clipped"]
            - 0.13 * (c["decimal_status"] == "ambiguous")
        )
```


analysis/reliability.py:119-168
```python
def choose(trials):
    def score(t):
        if t.value is None:
            return (-1, len(t.fields.get("trip") or {}), len(t.detections))
        matches = [u for u in trials if u.value == t.value]
        independent = len({u.support_group for u in matches}) > 1
        repeated = len({u.orientation for u in matches}) > 1
        prefix_matches = [
            u
            for u in matches
            if u.evidence.get("recovered_prefix")
            and u.odo.get("ocrConfidence", 0) >= 0.90
        ]

        prefix_bonus = (
            0.20
            if t.evidence.get("recovered_prefix") and len(prefix_matches) >= 2
            else 0.0
        )

        return (
            t.strength() + 0.23 * independent + 0.11 * repeated + prefix_bonus,
            t.odo["confidence"],
            len(t.detections),
        )

    winner = max(trials, key=score)

    for t in trials:
        if t.value is not None:
            print(
                f"[OCR-RANK] "
                f"pass={t.name} "
                f"value={t.value} "
                f"family={t.family} "
                f"strength={t.strength():.3f} "
                f"rank={score(t)[0]:.3f} "
                f"recovered_prefix="
                f"{t.evidence.get('recovered_prefix', False)}",
                flush=True,
            )

    print(f"[OCR-WINNER] " f"value={winner.value} " f"pass={winner.name}", flush=True)
    if winner.pick.get("analog_tenths"):
        # A padded crop may reproduce the digits but dilute the polarity signal.
        matching = [
            u for u in trials if u.value == winner.value and u.pick.get("analog_tenths")
        ]
        return max(matching, key=lambda u: (u.odo["confidence"], u.family == "full"))
    return winner
```


analysis/reliability.py:862-940
```python
def validate(best, trials):
    """Evidence ceilings. Repeated angles and versions of a crop count once."""
    c, field = best.pick, best.odo
    if not c:
        return
    support = {t.support_group for t in trials if t.value == best.value}
    confirmed_wheel = c.get("analog_tenths") and len(support) >= 2
    rival = any(
        t.value is not None
        and t.value != best.value
        and not (confirmed_wheel and t.family == "region" and t.pick["raw"] == c["raw"])
        and t.strength() >= best.strength() - 0.28
        for t in trials
    )
    labeled = c["from_odo_box"] or bool(best.evidence["labels"])
    drum = c.get("analog_tenths", False)
    dial = best.evidence["dial"]
    _, _, w, h = geometry(c)
    pitch = max(w, h) / max(c["digits"] * min(w, h), 1)
    credible = 0.28 <= pitch <= 1.5
    short = c["digits"] < 5 and not labeled and not c["has_unit"]
    uncertain_end = dial and c["digits"] == 5 and not labeled and not c["has_unit"]
    dimensions = {
        "recognition": field["ocrConfidence"],
        "display": 0.98 if labeled or drum else 0.94 if c["has_unit"] or dial else 0.86,
        "selection": 0.83 if rival or len(best.evidence["eligible"]) > 1 else 0.99,
        "completeness": 0.79 if short or uncertain_end or not credible else 0.98,
        "placement": field.get("decimalPlacementConfidence", 1.0),
        "consistency": (
            0.97 if len(support) >= 2 else 0.91 if labeled and c["has_unit"] else 0.87
        ),
    }
    best.evidence["dimensions"] = dimensions
    score = min(field["confidence"], *dimensions.values())
    if short and not labeled:
        clocks = {
            m[1] + m[2]
            for t in trials
            for d in t.detections
            if (m := re.search(r"\b(\d{1,2}):(\d{2})\b", d["text"]))
        }
        if c["raw"] in clocks:
            score = min(score, 0.65)
    if best.family == "region" and not best.evidence.get("linked") and not drum:
        if best.evidence.get("km_anchor", False):
            score = min(score, 0.79)
        else:
            score = min(score, 0.65)
    if score < 0.90:
        field.update(requiresReview=True, level="medium" if score >= 0.70 else "low")
    field["confidence"] = round(score, 3)

    # A clean crop cannot erase contradictory evidence from its parent frame.
    same_raw = [t for t in trials if t.value is not None and t.pick.get("raw") == c.get("raw")]
    ambiguous_parent = any(
        t.family == "full" and t.pick.get("suspected_noisy")
        and t.pick.get("decimal_status") == "ambiguous" for t in same_raw
    )
    conflicting_scale = any(
        t.value != best.value and t.pick.get("analog_tenths") != c.get("analog_tenths")
        and t.odo.get("ocrConfidence", 0) >= .90 for t in same_raw
    )
    missing_wheel = any(
        t.pick.get("analog_tenths") and t.pick.get("raw", "").startswith(c.get("raw", ""))
        and t.pick.get("digits") == c.get("digits", 0) + 1
        and t.odo.get("ocrConfidence", 0) >= .90 for t in trials
    )
    zero_wheel_conflict = bool(c.get("analog_tenths") and c.get("raw", "").endswith("0")) and any(
        t.value == best.value and t.pick.get("digits") == c.get("digits", 0) - 1
        and not t.pick.get("is_decimal") and t.odo.get("ocrConfidence", 0) >= .90
        for t in trials
    )
    if ambiguous_parent or conflicting_scale or missing_wheel or zero_wheel_conflict:
        field["requiresReview"] = True
        best.evidence["acceptance_blockers"] = {
            "ambiguous_parent": ambiguous_parent, "conflicting_scale": conflicting_scale,
            "missing_wheel": missing_wheel,
            "zero_wheel_conflict": zero_wheel_conflict,
        }
```


analysis/validation.py:105-274
```python
def refine_candidates(candidates, raw=None, groups=None, overlap=None, dashboard_type=None, image=None):
    """Prune weak noise, suppress clipped substrings, recompute confidence, and promote clear analog dials."""
    if not candidates:
        return candidates
    analog_context = dashboard_type in ('analog_dial', 'analog_dial_possible')
    by_id = {g['groupId']: g for g in groups} if groups else {}

    # 1 & 2. Prune weak noise (< 0.25) and suppress clipped substring partials per field.
    fields = {normalize_field_name(c.get('field')) for c in candidates if c.get('field')}
    pruned_fields = set()
    for field in fields:
        field_cands = [c for c in candidates if normalize_field_name(c.get('field')) == field]
        clean_cands = [
            c
            for c in field_cands
            if not c.get('suppressed')
            and float(c.get('recognitionScore') or c.get('maxRecognitionScore') or 0.0) >= 0.95
            and (
                float(c.get('confidence') or 0.0) >= 0.65
                or _clean_baseline_confidence(c, raw, by_id.get(c.get('groupId')), analog_context) >= 0.65
            )
        ]
        if not clean_cands:
            continue
        for other in field_cands:
            if other in clean_cands or other.get('suppressed'):
                continue
            conf = float(other.get('confidence') or 0.0)
            od = str(other.get('digits') if other.get('digits') is not None else other.get('value') or '')
            is_clipped_sub = bool(od) and any(
                len(od) < len(cd := str(clean.get('digits') if clean.get('digits') is not None else clean.get('value') or ''))
                and od in cd
                for clean in clean_cands
            ) and (int(other.get('passCount') or 1) <= 1 or conf < 0.65)
            if conf < 0.25:
                other['suppressed'] = True
                other['suppressionReason'] = 'pruned_weak_noise'
                pruned_fields.add(field)
            elif is_clipped_sub:
                other['suppressed'] = True
                other['suppressionReason'] = 'suppressed_clipped_substring'
                pruned_fields.add(field)

    # Recompute group conflicts and final confidence after pruning/suppression.
    if raw is not None and groups is not None and overlap is not None:
        suppressed_raw = {i for c in candidates if c.get('suppressed') for i in c.get('rawIndices', [])}
        covered_active = {i for c in candidates if not c.get('suppressed') for i in c.get('rawIndices', [])}
        effective_groups = {}
        for g in groups:
            active_idx = [i for i in g['rawIndices'] if i not in suppressed_raw]
            active_texts = {' '.join(raw[i]['text'].split()) for i in active_idx}
            effective_groups[g['groupId']] = {
                **g,
                'detectionCount': max(1, len(active_idx)),
                'hasConflict': len(active_texts) > 1,
            }
        active_cands = [c for c in candidates if not c.get('suppressed')]
        for c in active_cands:
            own_box = raw[c['rawIndices'][0]]['originalBox']
            c['resolvedAlternatives'] = []
            c['unresolvedConflict'] = False
            c['hasUnclippedConflict'] = False
            for other in active_cands:
                if other is c or (other['digits'], other['unit']) == (c['digits'], c['unit']):
                    continue
                same_region = other['groupId'] == c['groupId'] or overlap(own_box, raw[other['rawIndices'][0]]['originalBox']) >= 0.50
                if not same_region:
                    continue
                foreign = c['dominantOrientation'] not in other['orientations']
                resolved = c['orientationSupportCount'] >= 3 and foreign and other['passCount'] == 1
                if resolved:
                    partial = len(other['digits']) < len(c['digits']) and other['digits'] in c['digits']
                    c['resolvedAlternatives'].append(
                        dict(
                            groupId=other['groupId'],
                            digits=other['digits'],
                            reason='possible_partial_other_orientation' if partial else 'weak_other_orientation',
                        )
                    )
                else:
                    c['unresolvedConflict'] = True
                    c['hasUnclippedConflict'] = True
            for i in by_id[c['groupId']]['rawIndices']:
                if i not in covered_active and i not in suppressed_raw and raw[i]['confidence'] >= 0.90:
                    c['unresolvedConflict'] = True
                    c['hasUnclippedConflict'] = True
            eff_g = effective_groups[c['groupId']]
            c['hasConflict'] = bool(eff_g['hasConflict'] or c['unresolvedConflict'])
            distance_confidence(c, raw, eff_g, analog_context)
    elif pruned_fields:
        for field in pruned_fields:
            active = [
                c for c in candidates
                if not c.get('suppressed') and normalize_field_name(c.get('field')) == field
            ]
            distinct_digits = {
                str(c.get('digits') if c.get('digits') is not None else c.get('value') or '')
                for c in active
            }
            if len(distinct_digits) <= 1:
                for c in active:
                    c['hasConflict'] = False
                    c['unresolvedConflict'] = False
                    c['hasUnclippedConflict'] = False

    # 3. Analog dial promotion & visual 6-wheel decimal verification.
    if analog_context:
        active_odo = [
            c for c in candidates
            if not c.get('suppressed') and normalize_field_name(c.get('field')) == 'odometer'
        ]
        for c in active_odo:
            digits = str(c.get('digits') if c.get('digits') is not None else c.get('value') or '')
            rec = float(c.get('recognitionScore') or c.get('maxRecognitionScore') or 0.0)
            has_conflict = _has_unclipped_conflict(c, active_odo)
            if '.' in digits or len(digits) not in (5, 6):
                continue

            if len(digits) == 6 and image is not None and raw is not None and c.get('rawIndices'):
                ref_idx = next(
                    (i for i in c['rawIndices'] if digits in re.sub(r'\D', '', raw[i]['text'])),
                    c['rawIndices'][0],
                )
                raw_digits = re.sub(r'\D', '', raw[ref_idx]['text'])
                start_frac = (
                    (len(raw_digits) - len(digits)) / float(len(raw_digits))
                    if raw_digits.endswith(digits) and len(raw_digits) > len(digits)
                    else 0.0
                )
                dw = analyze_decimal_wheel(
                    image,
                    raw[ref_idx]['originalBox'],
                    num_digits=6,
                    start_frac=start_frac,
                )
                c['decimalStatus'] = dw['status']
                c['decimalPlacementConfidence'] = dw['decimalConfidence']
                c['ocrConfidence'] = round(rec, 3)

                if dw['status'] == 'ambiguous':
                    c['confidence'] = round(min(float(c.get('confidence') or 0.0), dw['decimalConfidence'], 0.64), 3)
                    c['level'] = 'low'
                    c['requiresReview'] = True
                    c['identitySupported'] = False
                    c['mechanicalPrecisionUnverified'] = True
                    continue

                if dw['status'] == 'decimal':
                    val_dec = round(float(digits) / 10.0, 1)
                    c['value'] = val_dec
                    c['digits'] = f'{val_dec:.1f}'

                base_conf = float(c.get('confidence') or 0.0)
                if rec >= 0.95 and not has_conflict:
                    base_conf = max(base_conf, 0.92)
                eff_conf = round(min(base_conf, dw['decimalConfidence']), 3)
                c['confidence'] = eff_conf
                c['level'] = level(eff_conf)
                c['requiresReview'] = eff_conf < 0.90 or has_conflict
                if not c['requiresReview']:
                    c['identitySupported'] = True
                    c['mechanicalPrecisionUnverified'] = False
            elif rec >= 0.95 and not has_conflict:
                c['confidence'] = round(max(float(c.get('confidence') or 0.0), 0.92), 3)
                c['level'] = 'high'
                c['requiresReview'] = False
                c['identitySupported'] = True
                c['mechanicalPrecisionUnverified'] = False

    return candidates
```


analysis/validation.py:357-387
```python
def confirm(candidates):
    """Promote validated candidates to confirmed parameters."""
    confirmed = {}
    active = [c for c in candidates if not c.get('suppressed')]
    for field in {c['field'] for c in active}:
        options = [c for c in active if c['field'] == field]
        valid = [
            c
            for c in options
            if c['identitySupported']
            and not c['unresolvedConflict']
            and c['meanRecognitionScore'] >= 0.90
            and c['reliablePassCount'] >= (2 if c['identity'] == 'explicit_label' else 3)
            and c['confidence'] >= (0.65 if c['identity'] == 'explicit_label' else 0.70)
        ]
        if not valid:
            continue
        best = max(valid, key=lambda c: c['confidence'])
        # Separate displays cannot be resolved by count, size or highest score.
        unresolved = [
            c
            for c in options
            if c['digits'] != best['digits']
            and not any(a['groupId'] == c['groupId'] and a['digits'] == c['digits'] for a in best['resolvedAlternatives'])
        ]
        units = {c['unit'] for c in options if c['digits'] == best['digits'] and c['unit']}
        if unresolved or len(units) > 1:
            continue
        best['requiresReview'] = False
        confirmed[field] = dict(best)
    return confirmed
```


analysis/validation.py:450-572
```python
def finalize(result):
    """Apply V2.2+ response policy: promote high-confidence distance fields and preserve raw OCR."""
    raw = result['rawOcr']
    confirmed = {
        normalize_field_name(field): dict(param, field=normalize_field_name(field))
        for field, param in result['parameters'].items()
    }
    candidates = result['candidateParameters']
    for c in candidates:
        if 'field' in c:
            c['field'] = normalize_field_name(c['field'])
    # Preserve even single-pass labelled readings as reviewable candidates.
    for field, (pattern, fixed_unit) in PATTERNS.items():
        for g in result['consolidatedOcr']:
            for c in g['candidates']:
                m = re.fullmatch(pattern, c['text'].strip(), re.I)
                if not m:
                    continue
                value = m.group(1)
                if field not in ('gear', 'time'):
                    value = float(value)
                    if value.is_integer():
                        value = int(value)
                if field == 'batteryPercentage' and value > 100:
                    continue
                unit = fixed_unit or (m.group(2) if m.lastindex == 2 else None)
                score = score_candidate(c['meanRecognitionScore'], c['passCount'], True, bool(unit), g['hasConflict'])
                candidates.append(
                    dict(
                        field=field,
                        value=value,
                        unit=unit,
                        text=c['text'],
                        confidence=score,
                        recognitionScore=c['maxRecognitionScore'],
                        rawIndices=c['rawIndices'],
                        passCount=c['passCount'],
                        hasConflict=g['hasConflict'],
                        identity='explicit_pattern',
                        requiresReview=True,
                    )
                )
    for c in candidates:
        if c.get('confidence') is not None:
            c['level'] = level(c['confidence'])
        c['confidenceKind'] = 'heuristic_uncalibrated'

    refine_candidates(candidates, dashboard_type=result.get('dashboardType'))

    # Promote high-confidence target fields unless a genuine unclipped digit conflict exists.
    has_high_conflict = False
    for field in TARGET_FIELDS:
        field_cands = [
            c for c in candidates
            if not c.get('suppressed') and c.get('field') == field and c.get('value') is not None
        ]
        high_cands = [c for c in field_cands if _is_high_confidence(c)]
        if high_cands:
            best = max(high_cands, key=lambda c: (float(c.get('confidence') or 0.0), int(c.get('passCount') or 0)))
            if _has_unclipped_conflict(best, field_cands):
                has_high_conflict = True
                confirmed.pop(field, None)
            else:
                best_key = (best.get('digits'), best.get('value'))
                for c in high_cands:
                    if (c.get('digits'), c.get('value')) == best_key:
                        c['requiresReview'] = False
                best['requiresReview'] = False
                confirmed[field] = dict(best, field=field, requiresReview=False)
        elif field in confirmed and _is_high_confidence(confirmed[field]):
            if _has_unclipped_conflict(confirmed[field], field_cands):
                has_high_conflict = True
                confirmed.pop(field, None)
            else:
                confirmed[field]['requiresReview'] = False

    # Optional explicit patterns are accepted only with agreement and no alternatives.
    for field in PATTERNS:
        opts = [c for c in candidates if c['field'] == field]
        if opts and len({(c['value'], c['unit']) for c in opts}) == 1:
            best = max(opts, key=lambda c: c['confidence'])
            if best['passCount'] >= 2 and not any(c['hasConflict'] for c in opts) and best['recognitionScore'] >= 0.90:
                confirmed[field] = dict(best, requiresReview=False)
    for field, parameter in confirmed.items():
        parameter.update(field=field, requiresReview=False)
        if parameter.get('confidence') is not None:
            parameter['level'] = level(parameter['confidence'])
            parameter['confidenceKind'] = 'heuristic_uncalibrated'
    trip_state, trip_reasons = trip_evidence(raw, candidates, confirmed)
    result.update(tripPresence=trip_state, tripReasons=trip_reasons)
    has_high_target = any(
        field in confirmed and _is_high_confidence(confirmed[field])
        for field in TARGET_FIELDS
    )
    if has_high_conflict:
        redo = True
    elif has_high_target:
        redo = False
    else:
        redo = 'odometer' not in confirmed or bool(trip_reasons)
    message = (
        'Dashboard data extracted successfully.'
        if not redo
        else 'Trip reading is unreadable or its presence is uncertain. Please retake the complete distance display.'
        if 'odometer' in confirmed
        else 'Odometer could not be reliably identified. Please retake the image with the distance display clearly visible.'
        if raw
        else 'No readable text detected. Please retake a clearer image.'
    )
    deduped_candidates = deduplicate_candidates(candidates, confirmed)
    result.update(
        status='REDO' if redo else 'SUCCESS',
        redoRequired=redo,
        message=message,
        retakeReason=message if redo else None,
        parameters=confirmed,
        extractedData=confirmed,
        candidateParameters=deduped_candidates,
        allDetectedData=raw,
        unconfirmedData=deduped_candidates,
    )
    result.pop('schemaVersion', None)
    return result
```


analysis/validation.py:575-643
```python
def format_response(result):
    """Build compact public V2 API response from internal pipeline output."""
    candidate_fields = (
        'field',
        'value',
        'digits',
        'unit',
        'recognitionScore',
        'ocrConfidence',
        'decimalStatus',
        'decimalPlacementConfidence',
        'confidence',
        'level',
        'requiresReview',
    )

    def select_fields(item, fields):
        return {key: item[key] for key in fields if key in item}

    def public_item(item, field, requires_review):
        item = dict(item, field=normalize_field_name(field))
        item.setdefault('value', None)
        item.setdefault('level', level(float(item.get('confidence') or 0.0)))
        item['requiresReview'] = bool(item.get('requiresReview', requires_review))
        return select_fields(item, candidate_fields)

    extracted_data = {
        normalize_field_name(field): public_item(item, field, False)
        for field, item in (result.get('extractedData') or {}).items()
        if isinstance(item, dict)
    }

    normalized_candidates = [
        dict(item, field=normalize_field_name(item['field'])) if 'field' in item else dict(item)
        for item in (result.get('candidateParameters') or [])
        if isinstance(item, dict) and isinstance(item.get('field'), str) and item['field']
    ]
    # Compact every public field, including optional readings, without changing
    # internal evidence or the pipeline's confirmation/scoring decisions.
    candidates = []
    seen_fields = set()
    for item in deduplicate_candidates(normalized_candidates, extracted_data):
        if item['field'] not in seen_fields:
            candidates.append(public_item(item, item['field'], True))
            seen_fields.add(item['field'])

    unique_text = {}
    for item in result.get('allDetectedData', []):
        text = item['text']
        if text not in unique_text or item['confidence'] > unique_text[text]['confidence']:
            unique_text[text] = item
    detected_data = [select_fields(item, ('text', 'confidence', 'level')) for item in unique_text.values()]

    response = {
        'status': result.get('status'),
        'redoRequired': bool(result.get('redoRequired', str(result.get('status', '')).upper() != 'SUCCESS')),
        'dashboardType': result.get('dashboardType'),
        'confidenceCalibration': result.get('confidenceCalibration'),
        'candidateParameters': candidates,
        'extractedData': extracted_data,
        'allDetectedData': detected_data,
        'message': result.get('message'),
    }
    if result.get('image') is not None:
        response['image'] = result['image']
    elif result.get('imageUrl') is not None:
        response['imageUrl'] = result['imageUrl']
    response['processingTimeSec'] = result.get('processingTimeSec')
    return response
```


## Opt-in replacement policy

analysis/additional_recovery/candidate_verification.py:6-202 aggregates by(value,orientation,decimal_status), sums agreement and retains max confidences/landmarks. Score tuple first component=OCR+.35 explicit+.25 landmark>1+.15 min(3,agreement)+.20 length≥5+.15 length6+.22 decimal+.12 whole−.40 ambiguous−.30 negative landmark; tie agreement,then confidence. Verified pool requires≥2 reads and OCR≥.80,or explicit ODO and OCR≥.88. Replacement requires a prefix/tick-unmerge/decimal-scale/orientation/digit-repair gate. Ambiguous mechanical decimal rejects. No verified candidate may clear known clock/upside-down-short baseline. Same numerical value retains baseline. A duplicated conditional returns keep_baseline on both sides of orig_val check (redundant expression).

dispatcher.py:_build_recovered_extracted caps recovery at.88 unless≥3 agreeing reads,OCR≥.92,decimal confidence absent or≥.92,and unambiguous; corroborated case caps.95. A short explicit≤3-digit candidate cannot be promoted by this path. These rules run only with additional recovery enabled; shadow records do not apply replacements.

