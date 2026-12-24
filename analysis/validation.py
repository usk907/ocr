"""Conservative distance validation, response policy, and public response formatting.

Evidence scores are heuristic and not probabilities of correctness.
"""
import os
import os
import re

from .acceptance import acceptance_fields

from .dashboard import LABEL, dial_context, distance, distance_confidence, score_candidate
from .decimal_wheel import analyze_decimal_wheel
from .numeric_recognizer import clean_numeric_token

# Explicit units establish these identities, not bare numbers.
PATTERNS = {
    'temperature': (r'(-?\d{1,3}(?:\.\d+)?)\s*°\s*([CF])', None),
    'speed': (r'(\d{1,3}(?:\.\d+)?)\s*(km\s*/\s*h|kmph|mph)', None),
    'batteryPercentage': (r'(?:BATTERY|SOC)\s*[:=]?\s*(\d{1,3})\s*%', '%'),
    'remainingRange': (r'RANGE\s*[:=]?\s*(\d{1,5})\s*(km|mi)', None),
    'gear': (r'GEAR\s*[:=]?\s*([1-9NRP])', None),
    'time': (r'((?:[01]?\d|2[0-3]):[0-5]\d)', None),
}


TARGET_FIELDS = ('odometer', 'trip', 'tripA', 'tripB')
_FIELD_ALIASES = {'trip_a': 'tripA', 'trip_b': 'tripB'}


def _decimal_marker_observations(raw):
    """Return OCR punctuation/printed tenths evidence in analyzer coordinates."""
    markers = {'.', ',', '1/10', '0.1'}
    return [
        {'text': str(obs.get('text', '')).strip(), 'box': obs['originalBox']}
        for obs in (raw or [])
        if str(obs.get('text', '')).strip().lower() in markers and obs.get('originalBox')
    ]


def normalize_field_name(field):
    """Normalize internal snake_case trip field names to camelCase API keys."""
    return _FIELD_ALIASES.get(field, field)


def level(score):
    """Map numeric heuristic confidence score to high/medium/low label."""
    return 'high' if score >= 0.90 else 'medium' if score >= 0.70 else 'low'


def _is_high_confidence(item):
    """Return True when a candidate/field has high confidence and a non-null value."""
    if not isinstance(item, dict) or item.get('value') is None:
        return False
    if item.get('decimalStatus') == 'ambiguous':
        return False
    conf = item.get('confidence')
    if conf is not None and float(conf) >= 0.90:
        return True
    return item.get('level') == 'high'


def _is_clipped_partial(candidate, other):
    """Return True when `other` is a weaker substring/clipped partial of `candidate`."""
    cd = str(candidate.get('digits') if candidate.get('digits') is not None else candidate.get('value') or '')
    od = str(other.get('digits') if other.get('digits') is not None else other.get('value') or '')
    if not cd or not od or len(od) >= len(cd):
        return False
    return od in cd and not _is_high_confidence(other)


def _has_unclipped_conflict(best, field_candidates):
    """Return True when a genuine unclipped digit or unit conflict exists for `best`."""
    if best.get('suppressed'):
        return False
    if 'hasUnclippedConflict' in best:
        if best['hasUnclippedConflict']:
            return True
    elif best.get('unresolvedConflict'):
        return True
    elif 'unresolvedConflict' not in best and best.get('hasConflict'):
        return True

    bd = str(best.get('digits') if best.get('digits') is not None else best.get('value') or '')
    resolved = {
        (a.get('groupId'), a.get('digits'))
        for a in best.get('resolvedAlternatives', [])
    }
    for other in field_candidates:
        if other is best or other.get('suppressed'):
            continue
        od = str(other.get('digits') if other.get('digits') is not None else other.get('value') or '')
        if not od or not bd or od == bd:
            continue
        if (other.get('groupId'), other.get('digits')) in resolved:
            continue
        if _is_clipped_partial(best, other):
            continue
        return True

    units = {
        c.get('unit')
        for c in field_candidates
        if not c.get('suppressed')
        and str(c.get('digits') if c.get('digits') is not None else c.get('value') or '') == bd
        and c.get('unit')
    }
    return len(units) > 1


def _clean_baseline_confidence(candidate, raw, group, analog_context):
    """Compute heuristic confidence before subtracting conflict penalties."""
    if raw is None or group is None:
        return float(candidate.get('confidence') or 0.0)
    count = candidate.get('reliablePassCount', candidate.get('passCount', 1))
    clean_group = dict(group, detectionCount=max(1, count), hasConflict=False)
    temp = dict(candidate, unresolvedConflict=False, resolvedAlternatives=[])
    return distance_confidence(temp, raw, clean_group, analog_context)


def refine_candidates(candidates, raw=None, groups=None, overlap=None, dashboard_type=None, image=None):
    """Prune weak noise, suppress clipped substrings, recompute confidence, and promote clear analog dials."""
    if not candidates:
        return candidates
    analog_context = dashboard_type in ('analog_dial', 'analog_dial_possible')
    by_id = {g['groupId']: g for g in groups} if groups else {}

    if (os.getenv('OCR_V2_EXCLUDE_DIAL_TICKS') == '1' and analog_context
            and raw is not None and overlap is not None):
        # A true mileage may contain the same digits as two speed markings.
        # Require repeated, spaced OCR of the dial markings at this location.
        spaced_ticks = []
        for observation in raw:
            tokens = observation['text'].strip().split()
            if (observation['confidence'] < 0.90 or len(tokens) != 2
                    or not all(re.fullmatch(r'[0-9]{2,3}', token) and int(token) in range(10, 261, 10) for token in tokens)
                    or not 10 <= abs(int(tokens[0]) - int(tokens[1])) <= 40):
                continue
            spaced_ticks.append((''.join(tokens), observation))
        for c in candidates:
            if (c.get('field') != 'odometer' or c.get('identity') == 'explicit_label'
                    or c.get('unit') or not c.get('rawIndices')):
                continue
            box = raw[c['rawIndices'][0]]['originalBox']
            supporting_passes = {obs['sourcePass'] for digits, obs in spaced_ticks
                                 if digits == c.get('digits') and overlap(box, obs['originalBox']) >= 0.50}
            if len(supporting_passes) >= 2:
                c.update(suppressed=True, suppressionReason='observed_merged_dial_ticks',
                         identitySupported=False, requiresReview=True, dialTickEvidence=sorted(supporting_passes))

    # 1 & 2. Prune weak noise (< 0.25) and suppress clipped substring partials per field.
    # Never prune high-recognition multi-pass alternatives or high-OCR longer superstrings
    # (e.g. '390094' at 0.98 behind '39009', or '11773' at 0.936 behind '1773').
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
        clean_digits = [
            str(clean.get('digits') if clean.get('digits') is not None else clean.get('value') or '')
            for clean in clean_cands
        ]
        for other in field_cands:
            if other in clean_cands or other.get('suppressed'):
                continue
            conf = float(other.get('confidence') or 0.0)
            o_rec = float(other.get('recognitionScore') or other.get('maxRecognitionScore') or 0.0)
            o_passes = int(other.get('passCount') or 1)
            od = str(other.get('digits') if other.get('digits') is not None else other.get('value') or '')
            is_clipped_sub = bool(od) and any(
                len(od) < len(cd) and od in cd for cd in clean_digits
            ) and (o_passes <= 1 or conf < 0.65)
            is_longer_super = bool(od) and '.' not in od and any(
                len(od) > len(cd) and '.' not in cd and (od.startswith(cd) or od.endswith(cd))
                for cd in clean_digits
            )
            strong_alt = (o_rec >= 0.85 and o_passes >= 2) or (is_longer_super and o_rec >= 0.90)
            if conf < 0.25 and not strong_alt:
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

        # 2b. Incomplete-reading safety guard: flag shorter odometer candidates when
        # raw OCR in the same spatial region contains a strong (>= 0.85) longer
        # prefix/suffix digit superstring (e.g. '39009' vs '390094', '1773' vs '11773k').
        for c in active_cands:
            if normalize_field_name(c.get('field')) != 'odometer':
                continue
            cd = str(c.get('digits') if c.get('digits') is not None else c.get('value') or '')
            if not cd or '.' in cd or not cd.isdigit() or len(cd) >= 7:
                continue
            own_box = raw[c['rawIndices'][0]]['originalBox'] if c.get('rawIndices') else None
            group_raw_idx = set(by_id.get(c['groupId'], {}).get('rawIndices', []))
            resolved_digits = {a.get('digits') for a in c.get('resolvedAlternatives', [])}
            longer_hits = set()
            for idx, r_obs in enumerate(raw):
                if float(r_obs.get('confidence') or 0.0) < 0.85:
                    continue
                same_loc = idx in group_raw_idx or (
                    own_box is not None and overlap(own_box, r_obs['originalBox']) >= 0.35
                )
                if not same_loc:
                    continue
                parsed_raw = clean_numeric_token(str(r_obs.get('text', '')), allow_truncated_unit=True)
                if not parsed_raw or parsed_raw['hasExplicitDecimal']:
                    continue
                od = parsed_raw['intDigits']
                if od in resolved_digits:
                    continue
                if len(cd) < len(od) <= 7 and (od.startswith(cd) or od.endswith(cd)):
                    longer_hits.add(od)
            if longer_hits:
                c['suspectedIncomplete'] = True
                c['incompleteEvidence'] = sorted(longer_hits)
                c['unresolvedConflict'] = True
                c['hasUnclippedConflict'] = True
                c['hasConflict'] = True
                c['confidence'] = round(min(float(c.get('confidence') or 0.0), 0.64), 3)
                c['level'] = 'low'
                c['requiresReview'] = True
                c['identitySupported'] = False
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
                    detections=(_decimal_marker_observations(raw)
                                if os.getenv('OCR_V2_EXPLICIT_DECIMAL_EVIDENCE') == '1' else None),
                )
                c['decimalStatus'] = dw['status']
                c['decimalPlacementConfidence'] = dw['decimalConfidence']
                c['ocrConfidence'] = round(rec, 3)
                if os.getenv('OCR_V2_EXPLICIT_DECIMAL_EVIDENCE') == '1':
                    c['explicitDecimalMarkerSupported'] = bool(dw.get('features', {}).get('explicitCue'))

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
                    c['digits'] = digits[:-1] + '.' + digits[-1]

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

    # A tight mechanical display can omit the dial ticks that establish analog
    # context. Use a contrasting final wheel only to surface a review hypothesis
    # when different OCR passes already agree on the preceding wheels.
    if (os.getenv('OCR_V2_DECIMAL_REVIEW') == '1' and not analog_context
            and image is not None and raw is not None and overlap is not None):
        options = [c for c in candidates if c.get('field') == 'odometer'
                   and not c.get('suppressed') and c.get('displaySupported')
                   and c.get('identity') != 'explicit_label'
                   and re.fullmatch(r'\d{6}', c.get('digits', ''))]
        hypotheses = []
        for c in options:
            if c.get('recognitionScore', 0) < 0.85 or c.get('confidence', 0) >= 0.65:
                continue
            box = raw[c['rawIndices'][0]]['originalBox']
            corroborating = [other for other in options if other is not c
                             and other['digits'][:5] == c['digits'][:5]
                             and other['digits'][-1] != c['digits'][-1]
                             and other.get('recognitionScore', 0) >= 0.80
                             and overlap(box, raw[other['rawIndices'][0]]['originalBox']) >= 0.5
                             and raw[other['rawIndices'][0]]['sourcePass'] != raw[c['rawIndices'][0]]['sourcePass']]
            if not corroborating:
                continue
            wheel = analyze_decimal_wheel(image, box, num_digits=6)
            if wheel['status'] == 'decimal' and wheel['decimalConfidence'] >= 0.95:
                hypotheses.append((c, wheel))
        for c, wheel in hypotheses:
            c['visualDecimalReview'] = True
            c['decimalStatus'] = 'decimal'
            c['decimalPlacementConfidence'] = wheel['decimalConfidence']
            c['digits'] = c['digits'][:-1] + '.' + c['digits'][-1]
            c['value'] = float(c['digits'])
            c['requiresReview'] = True
            c['identitySupported'] = False
            c['mechanicalPrecisionUnverified'] = True

    return candidates


def validate(candidates, raw, groups, overlap):
    """Resolve only spatially coincident, weak alternative orientations.

    Repeating preprocessing is correlated evidence, not independent trials.
    An isolated long number is insufficient to establish distance identity.
    """
    by_id = {g['groupId']: g for g in groups}
    analog = dial_context(raw)
    for c in candidates:
        orientations = c['orientations']
        c['dominantOrientation'] = max(orientations, key=orientations.get)
        c['reliablePassCount'] = sum(
            raw[i]['confidence'] >= 0.90
            for i in c['rawIndices']
            if raw[i].get('orientation') == c['dominantOrientation']
        )
        c['orientationSupportCount'] = c['reliablePassCount']
        if c['identity'] == 'explicit_label':
            c['reliablePassCount'] = sum(raw[i]['confidence'] >= 0.90 for i in c['rawIndices'])
        context, excluded = False, False
        for i in c['rawIndices']:
            o = raw[i]
            for other in raw:
                if other['sourcePass'] != o['sourcePass'] or other['confidence'] < 0.85:
                    continue
                text = other['text'].strip()
                context |= bool(re.fullmatch(r'SELECT|RESET|GEAR|ODO|TOTAL|TRIP\s*[AB]?', text, re.I))
                if re.search(r'RPM|km\s*/\s*h|kmph|mph|RANGE|SOC|BATTERY|VOLT|TEMP|TIME', text, re.I):
                    d = distance(o, other)
                    excluded |= d is not None and d <= 2
        c['identitySupported'] = c['identity'] == 'explicit_label' or (
            c['field'] == 'odometer' and not excluded and (c['unit'] or context)
        )
        # Dial context cannot distinguish drums from a mixed digital cluster.
        # Repeated whole digits may omit a contrasting fractional wheel. Until
        # its precision is established, do not promote an unlabelled integer.
        c['mechanicalPrecisionUnverified'] = analog and c['identity'] != 'explicit_label' and '.' not in c['digits']
        if c['mechanicalPrecisionUnverified']:
            c['identitySupported'] = False
        c['resolvedAlternatives'] = []
        c['unresolvedConflict'] = False
        c['hasUnclippedConflict'] = False
        own_box = raw[c['rawIndices'][0]]['originalBox']
        for other in candidates:
            if other is c or (other['digits'], other['unit']) == (c['digits'], c['unit']):
                continue
            same_region = other['groupId'] == c['groupId'] or overlap(own_box, raw[other['rawIndices'][0]]['originalBox']) >= 0.50
            if not same_region:
                continue
            other_orientations = other['orientations']
            foreign = c['dominantOrientation'] not in other_orientations
            # Require three strong matching passes before discounting a singleton
            # from a different orientation, even when that singleton scores higher.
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
                clipped_partial = (
                    len(other['digits']) < len(c['digits'])
                    and other['digits'] in c['digits']
                    and other['passCount'] <= 1
                )
                if not clipped_partial:
                    c['hasUnclippedConflict'] = True
        # Also preserve unparsed OCR conflicts in the same region.
        covered = {i for other in candidates for i in other['rawIndices']}
        for i in by_id[c['groupId']]['rawIndices']:
            if i not in covered and raw[i]['confidence'] >= 0.90:
                c['unresolvedConflict'] = True
                c['hasUnclippedConflict'] = True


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


def trip_evidence(raw, candidates, confirmed):
    """Determine trip display presence and any unresolved trip reasons."""
    required = set()
    for o in raw:
        for match in LABEL.finditer(o['text']):
            if match.group(0).upper().startswith('TR'):
                raw_key = 'trip_' + match.group(2).lower() if match.group(2) else 'trip'
                required.add(normalize_field_name(raw_key))
    tentative = any(c['field'].startswith('trip') for c in candidates)
    # An unlabelled decimal may be a trip even when its unit was missed.
    uncertain = any(re.fullmatch(r'\d{1,5}\.\d{1,2}', o['text'].strip()) for o in raw)
    normalized_confirmed = {normalize_field_name(k) for k in confirmed}
    missing = required - normalized_confirmed
    if missing:
        return 'displayed_unreadable', sorted(missing)
    if required or any(k.startswith('trip') for k in normalized_confirmed):
        return 'displayed_readable', []
    if tentative or uncertain:
        return 'unknown', ['trip_presence_uncertain']
    # This records lack of OCR evidence, not a claim of visually proven absence.
    return 'not_observed', []


def _candidate_rank_key(candidate, confirmed=None):
    field = normalize_field_name(candidate.get('field'))
    conf_item = (confirmed or {}).get(field)
    is_confirmed = bool(
        conf_item
        and (candidate.get('digits'), candidate.get('value'))
        == (conf_item.get('digits'), conf_item.get('value'))
    )
    return (
        is_confirmed,
        not candidate.get('suppressed'),
        not candidate.get('suspectedIncomplete', False),
        not candidate.get('requiresReview', True),
        candidate.get('identity') == 'explicit_label',
        bool(candidate.get('displaySupported')),
        bool(candidate.get('visualDecimalReview')),
        float(candidate.get('confidence') or 0.0),
        int(candidate.get('passCount') or 0),
        float(candidate.get('recognitionScore') or candidate.get('maxRecognitionScore') or 0.0),
    )


def deduplicate_candidates(candidates, confirmed=None):
    """Keep at most one highest-ranked candidate per target field."""
    best_by_field = {}
    other_candidates = []
    for c in candidates:
        if c.get('suppressionReason') == 'observed_merged_dial_ticks':
            continue
        field = normalize_field_name(c.get('field'))
        if field in TARGET_FIELDS:
            prev = best_by_field.get(field)
            if prev is None or _candidate_rank_key(c, confirmed) > _candidate_rank_key(prev, confirmed):
                best_by_field[field] = c
        else:
            other_candidates.append(c)
    deduped = list(best_by_field.values()) + other_candidates
    deduped.sort(key=lambda c: _candidate_rank_key(c, confirmed), reverse=True)
    return deduped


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
            verification_required = (field == 'odometer' and os.getenv('OCR_V2_VERIFY_EARLY_EXIT') == '1')
            verified = (not verification_required or
                        (best.get('identitySupported') is True
                        and (best.get('reliablePassCount') or 0) >= 2
                        and not best.get('mechanicalPrecisionUnverified')
                        and not best.get('digitAgreementUnverified')))
            if _has_unclipped_conflict(best, field_cands) or best.get('suspectedIncomplete') or not verified:
                has_high_conflict = True
                confirmed.pop(field, None)
                if verification_required:
                    best['requiresReview'] = True
            else:
                best_key = (best.get('digits'), best.get('value'))
                for c in high_cands:
                    if (c.get('digits'), c.get('value')) == best_key:
                        c['requiresReview'] = False
                best['requiresReview'] = False
                confirmed[field] = dict(best, field=field, requiresReview=False)
        elif field in confirmed and _is_high_confidence(confirmed[field]):
            if _has_unclipped_conflict(confirmed[field], field_cands) or confirmed[field].get('suspectedIncomplete'):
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
    # Flag-gated conservative digital-only auto-accept (never analog/unknown).
    if os.getenv('ODO_DIGITAL_AUTO_ACCEPT') == '1' and result.get('dashboardType') not in ('analog_dial', 'analog_dial_possible'):
        if 'odometer' not in confirmed and not trip_reasons:
            active_odo = [x for x in candidates if x.get('field') == 'odometer' and not x.get('suppressed')]
            dig_opts = [
                c for c in active_odo
                if c.get('value') is not None
                and not c.get('suspectedIncomplete')
                and c.get('decimalStatus') != 'ambiguous'
                and not _has_unclipped_conflict(c, active_odo)
                and float(c.get('recognitionScore') or c.get('maxRecognitionScore') or 0.0) >= 0.95
                and float(c.get('meanRecognitionScore') or c.get('recognitionScore') or 0.0) >= 0.95
                and int(c.get('passCount') or 0) >= 2
                and c.get('dominantOrientation') == 'original'
                and (c.get('identity') == 'explicit_label' or bool(c.get('unit')) or int(c.get('passCount') or 0) >= 3)
            ]
            if dig_opts:
                best_dig = max(
                    dig_opts,
                    key=lambda c: (
                        c.get('identity') == 'explicit_label',
                        bool(c.get('unit')),
                        int(c.get('passCount') or 0),
                        float(c.get('confidence') or 0.0),
                    ),
                )
                # Extra safety: block auto-accept if rawOcr contains any conflicting
                # high-confidence (>= 0.90) distance reading in the same spatial region.
                bd = str(best_dig.get('digits') or '').replace(',', '')
                own_box = raw[best_dig['rawIndices'][0]]['originalBox'] if best_dig.get('rawIndices') else None
                raw_conflict = False
                for r_obs in raw:
                    if float(r_obs.get('confidence') or 0.0) < 0.90:
                        continue
                    parsed_r = clean_numeric_token(str(r_obs.get('text', '')), allow_truncated_unit=True)
                    if not parsed_r or len(parsed_r['intDigits']) < 4:
                        continue
                    rd = parsed_r['digits']
                    if rd == bd:
                        continue
                    if own_box is not None and r_obs.get('originalBox'):
                        # Check coarse bounding-box overlap to catch pruned same-region conflicts.
                        ax = [p[0] for p in own_box]
                        ay = [p[1] for p in own_box]
                        bx = [p[0] for p in r_obs['originalBox']]
                        by = [p[1] for p in r_obs['originalBox']]
                        ix = max(0.0, min(max(ax), max(bx)) - max(min(ax), min(bx)))
                        iy = max(0.0, min(max(ay), max(by)) - max(min(ay), min(by)))
                        inter = ix * iy
                        a_area = max(1.0, (max(ax) - min(ax)) * (max(ay) - min(ay)))
                        b_area = max(1.0, (max(bx) - min(bx)) * (max(by) - min(by)))
                        if inter / min(a_area, b_area) >= 0.40:
                            raw_conflict = True
                            break
                if not raw_conflict:
                    best_dig['originalConfidence'] = best_dig.get('confidence')
                    best_dig['confidence'] = round(max(float(best_dig.get('confidence') or 0.0), 0.90), 3)
                    best_dig['level'] = 'high'
                    best_dig['requiresReview'] = False
                    best_dig['identitySupported'] = True
                    best_dig['digitalAutoAccepted'] = True
                    confirmed['odometer'] = dict(best_dig, field='odometer', requiresReview=False)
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
        'decimalPosition',
        'unitSource',
    )

    def select_fields(item, fields):
        return {key: item[key] for key in fields if key in item}

    def public_item(item, field, requires_review):
        item = dict(item, field=normalize_field_name(field))
        item.setdefault('value', None)
        item.setdefault('level', level(float(item.get('confidence') or 0.0)))
        if isinstance(item.get('digits'), str) and re.fullmatch(r'\d+(?:\.\d+)?', item['digits']):
            item['decimalPosition'] = len(item['digits'].split('.')[0])
        if field == 'odometer' and isinstance(item.get('unit'), str):
            observed_unit = any(re.search(r'\b(?:km|mi|miles)\b', str(raw.get('text', '')), re.I)
                                for raw in result.get('rawOcr', []))
            item['unitSource'] = 'observed' if observed_unit else 'defaulted'
        item['requiresReview'] = bool(item.get('requiresReview', requires_review))
        return select_fields(item, candidate_fields)

    extracted_data = {
        normalize_field_name(field): public_item(item, field, False)
        for field, item in (result.get('extractedData') or {}).items()
        if isinstance(item, dict)
    }
    for key, item in extracted_data.items():
        if key == 'odometer' and 'unitSource' not in item and isinstance(item.get('unit'), str):
            observed = any(re.search(r'\b(?:km|mi|miles)\b', str(raw.get('text', '')), re.I)
                           for raw in result.get('rawOcr', []))
            item['unitSource'] = 'observed' if observed else 'defaulted'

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
    original_odo = (result.get('extractedData') or {}).get('odometer') or {}
    decision_item = {**original_odo, **extracted_data.get('odometer', {})}
    inferred_analog = (bool(original_odo) and result.get('dashboardType') in ('analog_dial', 'analog_dial_possible')
                       and original_odo.get('identity') != 'explicit_label'
                       and not original_odo.get('independentDigitsVerified'))
    if inferred_analog:
        # A high-confidence sequence from repeated views of one analog display
        # can still miss a wheel or repeat the same OCR error.
        decision_item.update(digitAgreementUnverified=True, requiresReview=True)
        if original_odo.get('decimalStatus') not in ('decimal', 'whole'):
            decision_item['mechanicalPrecisionUnverified'] = True
        if 'odometer' in extracted_data:
            extracted_data['odometer']['requiresReview'] = True
        for candidate in candidates:
            if candidate.get('field') == 'odometer':
                candidate['requiresReview'] = True
    response.update(acceptance_fields(decision_item, redo=response['redoRequired']))
    if 'hybridShadow' in result:
        response['hybridShadow'] = result['hybridShadow']
    return response
