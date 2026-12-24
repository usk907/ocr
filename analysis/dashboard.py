"""Conservative semantic extraction, reading parsing, and heuristic confidence scoring.

OCR confidence is not calibrated accuracy. Labels and contextual distance
proposals are kept separate for validation; no magnitude ordering, inferred
decimal positions, or default units.
"""
import math
import os
import re

LABEL = re.compile(r'\b(ODO(?:METER)?|TOTAL|TR[I1L]P\s*([AB]))(?=\b|\d)|\b(TR[I1L]P)(?=\b|\d)', re.I)
NUMBER = re.compile(r'(?<![\w.:])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?(?![\w.:])')
UNIT = re.compile(r'(?<![A-Za-z])(km|mi|miles)\b(?!\s*(?:/|ph))', re.I)
EXCLUDE = re.compile(r'(?:km\s*/\s*h|kmph|mph|rpm|km/l|l/100|mpg|\d:\d|\d/\d|\d-\d|phone|tel)', re.I)
DISTANCE = re.compile(
    r'^\s*(?:(ODO(?:METER)?|TOTAL|TR[I1L]P\s*[AB]?)\s*[:=]?\s*)?((?:\d{1,3}(?:,\d{3})+|\d{1,7})(?:\.\d{1,2})?)\s*(km|mi|miles)?\s*$',
    re.I,
)


DIGIT_TOKEN_RE = re.compile(r'(?<!\d)\d+(?!\d)')
PHONE_10_RE = re.compile(r'^[6-9]\d{9}$')


def _has_invalid_digit_token(text):
    """Reject >7-digit numbers and 10-digit phone numbers before slicing."""
    for token in DIGIT_TOKEN_RE.findall(text):
        if len(token) > 7 or PHONE_10_RE.fullmatch(token):
            return True
    return False


_SPEEDO_TICKS = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160, 180, 200, 220, 240, 260}
_ICON_PREFIX_KM_RE = re.compile(r'^\s*(?:[cC]0|0{1,2})\s+(\d{4,7})\s*(km|mi|miles)\s*$', re.I)
_TRIP_LABEL_RE = re.compile(r'\bTR[I1L]?P(?:\s*[AB])?\b', re.I)


def _digital_field_guard_enabled():
    return os.getenv('ODO_DIGITAL_FIELD_GUARD') == '1'


def _is_merged_speedo_pair(digits_only):
    """Return True for concatenated speedometer tick sequences like '80100' or '100120'."""
    if not digits_only.isdigit() or len(digits_only) < 4:
        return False
    for first in _SPEEDO_TICKS:
        for step in (-20, -10, 10, 20):
            text = str(first)
            tick = first + step
            while tick in _SPEEDO_TICKS and len(text) < len(digits_only):
                text += str(tick)
                if text == digits_only:
                    return True
                tick += step
    return False


def parse_reading(text):
    """Parse a single OCR string into a distance reading dict, or None."""
    if _has_invalid_digit_token(text):
        return None
    if _digital_field_guard_enabled():
        raw_s = text.strip()
        # Handle trailing lonely punctuation dot from OCR (e.g. '35860.', '180699.')
        if re.fullmatch(r'(?:\d{1,3}(?:,\d{3})+|\d{4,7})\.', raw_s):
            text = raw_s[:-1]
        else:
            m_icon = _ICON_PREFIX_KM_RE.fullmatch(raw_s)
            if m_icon:
                text = f"{m_icon.group(1)} {m_icon.group(2)}"
    m = DISTANCE.fullmatch(text)
    if not m:
        return None
    label, digits, unit = m.groups()
    digits = digits.replace(',', '')
    if len(digits.split('.')[0]) > 7:
        return None
    key = None
    if label:
        label = label.upper().replace(' ', '')
        key = ('trip_' + label[-1].lower() if label[-1] in 'AB' else 'trip') if label.startswith('TR') else 'odometer'
    value = float(digits)
    return dict(
        value=int(value) if value.is_integer() else value,
        digits=digits,
        unit=('km' if unit.lower() == 'km' else 'mi') if unit else None,
        field=key,
    )


def dial_context(raw):
    """Mechanical context is a heuristic; never infer tenths from digit count."""
    ticks = {
        int(d['text'].strip())
        for d in raw
        if re.fullmatch(r'\d{2,3}', d['text'].strip()) and int(d['text'].strip()) in range(10, 261, 10)
    }
    return len(ticks) >= 3


def geometry(det):
    xs, ys = zip(*det['box'])
    return (
        (min(xs) + max(xs)) / 2,
        (min(ys) + max(ys)) / 2,
        max(max(xs) - min(xs), 1),
        max(max(ys) - min(ys), 1),
    )


def distance(a, b):
    ax, ay, aw, ah = geometry(a)
    bx, by, bw, bh = geometry(b)
    scale = max(ah, bh)
    dx = max(0, abs(ax - bx) - (aw + bw) / 2) / scale
    dy = max(0, abs(ay - by) - (ah + bh) / 2) / scale
    # Permit row or column association; reject diagonal/distant labels.
    if (abs(ay - by) <= scale and dx <= 6) or (abs(ax - bx) <= max(aw, bw) / 2 and dy <= 3):
        return math.hypot(dx, dy)
    return None


def extract(detections, minimum_score=0.90):
    """Associate explicit odometer/trip labels with nearby numeric readings."""
    labels, candidates, units = [], [], []
    for index, det in enumerate(detections):
        text = det['text'].strip()
        if EXCLUDE.search(text) or _has_invalid_digit_token(text):
            continue
        found = list(LABEL.finditer(text))
        for match in found:
            token = match.group(0).upper()
            key = ('trip_' + match.group(2).lower()) if match.group(2) else ('trip' if token.startswith('TR') else 'odometer')
            labels.append((key, index, det))
        unit_match = UNIT.search(text)
        unit = ('km' if unit_match.group(1).lower() == 'km' else 'mi') if unit_match else None
        if unit:
            units.append((unit, index, det))
        # Reject arbitrary text, timestamps, and multiple values in one OCR box.
        clean = LABEL.sub(' ', text)
        clean = UNIT.sub(' ', clean).strip(' :=')
        numbers = list(NUMBER.finditer(clean))
        residue = NUMBER.sub('', clean).strip(' :=')
        if len(numbers) != 1 or residue or len(found) > 1:
            continue
        number = numbers[0].group().replace(',', '')
        if len(number.replace('.', '')) > 7:
            continue
        value = float(number)
        if value >= 10_000_000:
            continue
        candidates.append({
            'value': int(value) if value.is_integer() else value,
            'unit': unit,
            'digits': number,
            'index': index,
            'det': det,
            'inline': [k for k, i, _ in labels if i == index],
        })
    assignments = {}
    ambiguous = set()
    used = {}
    for key, index, label in labels:
        residue = UNIT.sub(' ', LABEL.sub(' ', label['text'])).strip(' :=')
        if residue and not any(c['index'] == index for c in candidates):
            # A masked/garbled inline reading must not steal a nearby odometer.
            continue
        options = []
        for cand in candidates:
            if cand['inline'] and key not in cand['inline']:
                continue
            d = -1 if cand['index'] == index else distance(label, cand['det'])
            if d is not None:
                options.append((d, cand))
        options.sort(key=lambda pair: pair[0])
        if not options:
            continue
        if len(options) > 1 and options[1][0] - options[0][0] < 0.5:
            ambiguous.add(key)
            continue
        cand = options[0][1]
        score = min(float(label['confidence']), float(cand['det']['confidence']))
        if score < minimum_score:
            continue
        if key in assignments and assignments[key]['value'] != cand['value']:
            ambiguous.add(key)
        if cand['index'] in used and used[cand['index']] != key:
            ambiguous.update((key, used[cand['index']]))
        used[cand['index']] = key
        unit = cand['unit']
        if unit is None:
            nearby = [(distance(cand['det'], u), value) for value, _, u in units if u['confidence'] >= minimum_score]
            nearby = [(d, value) for d, value in nearby if d is not None and d <= 2]
            if len({value for _, value in nearby}) == 1:
                unit = nearby[0][1]
        assignments[key] = {
            'value': cand['value'],
            'digits': cand['digits'],
            'unit': unit,
            'confidence': None,
            'recognitionScore': round(score, 3),
            'evidence': {'text': cand['det']['text'], 'label': label['text'], 'box': cand['det']['box']},
        }
    return {key: value for key, value in assignments.items() if key not in ambiguous}


def score_candidate(recognition, passes, labelled=False, unit=False, conflict=False):
    """Evidence score, not a probability of correctness."""
    score = 0.40 * recognition + 0.15 * min(passes, 3) + 0.20 * labelled + 0.08 * unit - 0.15 * conflict
    return round(max(0.0, min(0.99, score)), 3)


def distance_confidence(candidate, raw, group, analog_context=False):
    """Candidate-only heuristic. Unknown visual features earn no credit."""
    observations = [raw[i] for i in candidate['rawIndices']]
    scores = [float(o['confidence']) for o in observations]
    mean = sum(scores) / len(scores)
    count = candidate.get('reliablePassCount', candidate['passCount'])
    resolved = candidate.get('resolvedAlternatives', [])
    agreement = count / max(count, group['detectionCount'] - len(resolved))
    conflict = candidate.get('unresolvedConflict', group['hasConflict'])
    # Whole OCR-box orientation consistency, not individual digit alignment.
    angles = []
    for o in observations:
        a, b = o['originalBox'][:2]
        if a != b:
            angles.append(math.atan2(b[1] - a[1], b[0] - a[0]) % math.pi)
    alignment = 0.0
    if len(angles) >= 2:
        alignment = sum(
            min(abs(a - b), math.pi - abs(a - b)) <= math.radians(15)
            for i, a in enumerate(angles)
            for b in angles[i + 1 :]
        ) / (len(angles) * (len(angles) - 1) / 2)
    display = candidate.get('displayScore', 0.0)
    labelled = candidate['identity'] == 'explicit_label'
    evidence = {
        'recognitionMean': round(mean, 4),
        'passAgreement': round(agreement, 4),
        'displayScore': display,
        'analogDialContext': bool(analog_context),
        'explicitLabel': labelled,
        'unitPresent': bool(candidate['unit']),
        'hasConflict': conflict,
        'resolvedAlternatives': resolved,
        'boxAlignmentConsistency': round(alignment, 4),
        'digitCompleteness': None,
        'mechanicalPrecisionUnverified': candidate.get('mechanicalPrecisionUnverified', False),
        'verifiedDisplayType': None,
    }
    # Dial ticks are weak context, not proof of mechanical digits.
    parts = {
        'recognition': 0.30 * mean,
        'repeatSupport': 0.25 * min(count / 3, 1),
        'agreement': 0.15 * agreement,
        'display': 0.08 * display,
        'label': 0.10 * labelled,
        'unit': 0.02 * bool(candidate['unit']),
        'alignment': 0.05 * alignment,
        'conflictPenalty': -0.20 * conflict,
    }
    score = round(max(0.0, min(0.99, sum(parts.values()))), 3)
    candidate.update(
        confidence=score,
        meanRecognitionScore=round(mean, 4),
        confidenceEvidence=evidence,
        confidenceBreakdown={k: round(v, 4) for k, v in parts.items()},
        confidenceModel='distance_evidence_v2',
    )
    return score


def semantic_candidates(groups, raw, pass_meta, image_height=None):
    """Build and merge distance candidates from consolidated OCR groups."""
    analog = dial_context(raw)
    associated = {}
    for name in pass_meta:
        observations = [(i, o) for i, o in enumerate(raw) if o['sourcePass'] == name]
        for field, p in extract([o for _, o in observations]).items():
            for i, o in observations:
                if o['box'] == p['evidence']['box']:
                    associated[i] = (field, p['unit'])
    results = []
    field_guard = _digital_field_guard_enabled()
    # Collect same-pass ODO/TOTAL and TRP/TRIP labels when field guard is enabled.
    pass_odo_labels = {}
    pass_trip_labels = {}
    if field_guard:
        for o in raw:
            t_s = o['text'].strip()
            if re.search(r'\b(?:ODO(?:METER)?|TOTAL)\b', t_s, re.I):
                pass_odo_labels.setdefault(o['sourcePass'], []).append(o)
            if _TRIP_LABEL_RE.search(t_s):
                pass_trip_labels.setdefault(o['sourcePass'], []).append(o)
    for g in groups:
        if image_height and image_height > 0:
            ys = [pt[1] for pt in g['originalBox']]
            y_center = (min(ys) + max(ys)) / 2.0
            if y_center / image_height > 0.78:
                continue
        for c in g['candidates']:
            p = parse_reading(c['text'])
            if not p:
                continue
            digits = p['digits']
            field = p['field']
            if field_guard and not field and '.' not in digits and _is_merged_speedo_pair(digits):
                continue
            associations = {associated[i] for i in c['rawIndices'] if i in associated}
            if len(associations) == 1:
                field, associated_unit = next(iter(associations))
                p['unit'] = p['unit'] or associated_unit
            if not field:
                if '.' in digits:
                    field = 'trip'
                elif '.' not in digits and 4 <= len(digits) <= 7:
                    field = 'odometer'
                elif field_guard and '.' not in digits and len(digits) == 3:
                    # Allow 3-digit integer odometer only with nearby ODO/TOTAL label.
                    has_odo_ctx = any(
                        distance(raw[i], lbl) is not None and (distance(raw[i], lbl) or 99) <= 2.5
                        for i in c['rawIndices']
                        for lbl in pass_odo_labels.get(raw[i]['sourcePass'], [])
                    )
                    if has_odo_ctx:
                        field = 'odometer'
                    else:
                        continue
                else:
                    continue
            # When field guard is active, demote unlabelled readings sitting directly adjacent to TRP/TRIP.
            if field_guard and field == 'odometer' and not p['field'] and len(associations) == 0:
                near_trip = any(
                    (d := distance(raw[i], lbl)) is not None and d <= 1.2
                    for i in c['rawIndices']
                    for lbl in pass_trip_labels.get(raw[i]['sourcePass'], [])
                )
                if near_trip:
                    field = 'trip'
            # Identity proposals are checked by the multi-evidence validator.
            labelled = bool(p['field']) or len(associations) == 1
            upright = sum(pass_meta[raw[i]['sourcePass']]['orientation'] == 'original' for i in c['rawIndices'])
            score = score_candidate(c['meanRecognitionScore'], c['passCount'], labelled, bool(p['unit']), g['hasConflict'])
            results.append(
                dict(
                    p,
                    field=field,
                    groupId=g['groupId'],
                    text=c['text'],
                    recognitionScore=c['maxRecognitionScore'],
                    confidence=score,
                    confidenceKind='heuristic',
                    passCount=c['passCount'],
                    uprightPassCount=upright,
                    rawIndices=c['rawIndices'],
                    hasConflict=g['hasConflict'],
                    identity='explicit_label' if labelled else 'inferred',
                    precision='as_read',
                    requiresReview=True,
                )
            )
            results[-1]['orientations'] = {
                name: sum(pass_meta[raw[i]['sourcePass']]['orientation'] == name for i in c['rawIndices'])
                for name in {pass_meta[raw[i]['sourcePass']]['orientation'] for i in c['rawIndices']}
            }
    # Label/unit OCR may vary while the actual digits agree. Combine semantic
    # agreement only within the same spatial group, retaining every raw index.
    merged = {}
    for c in results:
        merged.setdefault((c['groupId'], c['field'], c['digits']), []).append(c)
    results = []
    for variants in merged.values():
        units = {c['unit'] for c in variants if c['unit']}
        if len(units) > 1:
            results.extend(variants)
            continue
        c = dict(variants[0])
        indices = sorted({i for v in variants for i in v['rawIndices']})
        c.update(
            rawIndices=indices,
            unit=next(iter(units), None),
            passCount=len({raw[i]['sourcePass'] for i in indices}),
            recognitionScore=max(raw[i]['confidence'] for i in indices),
            identity='explicit_label' if any(v['identity'] == 'explicit_label' for v in variants) else 'inferred',
        )
        c['orientations'] = {
            name: sum(pass_meta[raw[i]['sourcePass']]['orientation'] == name for i in indices)
            for name in {pass_meta[raw[i]['sourcePass']]['orientation'] for i in indices}
        }
        results.append(c)
    results.sort(key=lambda c: (c['identity'] == 'explicit_label', c['confidence'], c['passCount']), reverse=True)
    return results, ('analog_dial_possible' if analog else 'unknown')
