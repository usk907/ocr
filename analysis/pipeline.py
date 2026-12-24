"""V2 dashboard OCR/preprocessing pipeline and quality/region helpers."""
import os
import re
import time

import cv2
import numpy as np

from analog_deskew import deskew_and_read_analog
from parsers.odometer import parse_odometer

from .dashboard import LABEL, dial_context, distance_confidence, extract, parse_reading, semantic_candidates
from .detector import annotate
from .acceptance import odometer_decision
from .validation import confirm, finalize, level, refine_candidates, trip_evidence, validate


_DIGITAL_CLUSTER_RE = re.compile(
    r'\b(?:ODO(?:METER)?|TOTAL|TR[I1L]?P(?:\s*[AB])?|GEAR|RANGE|BATTERY|SOC)\b|\b[0-2]?\d:[0-5]\d\b',
    re.I,
)


def _has_digital_cluster_context(raw_ocr):
    """Return True when OCR contains explicit digital-LCD labels."""
    return any(_DIGITAL_CLUSTER_RE.search(str(o.get('text', ''))) for o in raw_ocr)


def _skip_analog_deskew_for_digital():
    return os.getenv('ODO_SKIP_ANALOG_DESKEW_FOR_DIGITAL') == '1'


_ROTATIONS = {
    'cw': cv2.ROTATE_90_CLOCKWISE,
    'ccw': cv2.ROTATE_90_COUNTERCLOCKWISE,
    '180': cv2.ROTATE_180,
}


def _rotate_if_needed(image, orientation):
    rotation = _ROTATIONS.get(orientation)
    return cv2.rotate(image, rotation) if rotation is not None else image


def _map_analog_deskew_detections(detections, crop_w, crop_h, applied_angle):
    """Map deskewed+upscaled (1.75x) analog crop boxes back into dial_crop coordinates."""
    inv_mat = None
    if abs(applied_angle) >= 0.5:
        cx, cy = crop_w / 2.0, crop_h / 2.0
        mat = cv2.getRotationMatrix2D((cx, cy), applied_angle, 1.0)
        cos_v, sin_v = abs(mat[0, 0]), abs(mat[0, 1])
        new_w = int((crop_h * sin_v) + (crop_w * cos_v))
        new_h = int((crop_h * cos_v) + (crop_w * sin_v))
        mat[0, 2] += (new_w / 2.0) - cx
        mat[1, 2] += (new_h / 2.0) - cy
        inv_mat = cv2.invertAffineTransform(mat)

    mapped = []
    for det in detections:
        pts = []
        for px, py in det['box']:
            rx, ry = float(px) / 1.75, float(py) / 1.75
            if inv_mat is not None:
                ox = inv_mat[0, 0] * rx + inv_mat[0, 1] * ry + inv_mat[0, 2]
                oy = inv_mat[1, 0] * rx + inv_mat[1, 1] * ry + inv_mat[1, 2]
            else:
                ox, oy = rx, ry
            ox = max(0.0, min(float(crop_w), ox))
            oy = max(0.0, min(float(crop_h), oy))
            pts.append([round(ox, 3), round(oy, 3)])
        mapped.append({**det, 'box': pts})
    return mapped


def assess(image):
    """Compute basic brightness, sharpness, and clipping metrics for an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        'meanBrightness': round(float(gray.mean()), 2),
        'laplacianVariance': round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        'brightPixelFraction': round(float(np.mean(gray >= 250)), 4),
        'darkPixelFraction': round(float(np.mean(gray <= 10)), 4),
        'lightingHeuristic': 'night' if gray.mean() < 75 else 'day',
    }


def candidate_regions(groups, image, limit=2):
    """Crop high-value candidate display regions from the original image."""
    h, w = image.shape[:2]
    padded = os.getenv('OCR_V2_PADDED_REGIONS') == '1'
    ranked = []
    for g in groups:
        readings = [p for c in g['candidates'] if (p := parse_reading(c['text']))
                    and (len(p['digits'].split('.')[0]) >= 4 or p['field'])]
        if not readings:
            continue
        if padded and all(p['field'] not in (None, 'odometer') for p in readings):
            continue
        xs, ys = zip(*g['originalBox'])
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        y_center = (min(ys) + max(ys)) / 2.0
        if min(bw, bh) < 2 or (h > 0 and y_center / h > 0.78):
            continue
        pad_x = max(bw * 0.25, bh * 1.25) if padded else bw * 0.25
        x1 = max(0, int(min(xs) - pad_x))
        x2 = min(w, int(max(xs) + pad_x + 1))
        y1 = max(0, int(min(ys) - bh * 0.65))
        y2 = min(h, int(max(ys) + bh * 0.65 + 1))
        if x2 <= x1 or y2 <= y1:
            continue
        identity = max((2 if p['field'] == 'odometer' else int(bool(p['unit'])) for p in readings)) if padded else 0
        ranked.append((identity, max(c['maxRecognitionScore'] for c in g['candidates']), x1, y1, x2, y2))
    for _, _, x1, y1, x2, y2 in sorted(ranked, reverse=True)[:limit]:
        crop = image[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        scale = min(3.0, 960 / max(ch, cw))
        resized = cv2.resize(
            crop,
            (max(1, round(cw * scale)), max(1, round(ch * scale))),
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )
        yield resized, (x1, y1, cw, ch)


class DashboardAnalyzer:
    """Multi-pass OCR and evidence aggregation pipeline for dashboard images."""

    def __init__(self, engine, enhance, detector=None):
        self.engine, self.enhance = engine, enhance
        self.detector = detector

    @staticmethod
    def confidence_level(score):
        return level(score)

    @staticmethod
    def original_box(box, meta, image_width, image_height):
        # Invert rotation, then resize, using actual pre-rotation dimensions.
        w, h = meta['resizeWidth'], meta['resizeHeight']
        orientation = meta['orientation']
        result = []
        for x, y in box:
            x, y = float(x), float(y)
            if orientation == 'cw':
                x, y = y, h - 1 - x
            elif orientation == 'ccw':
                x, y = w - 1 - y, x
            elif orientation == '180':
                x, y = w - 1 - x, h - 1 - y
            ox, oy, cw, ch = meta.get('crop', (0, 0, image_width, image_height))
            x = ox + (x + 0.5) * cw / w - 0.5
            y = oy + (y + 0.5) * ch / h - 0.5
            result.append([round(x, 3), round(y, 3)])
        return result

    def collect_raw_ocr(self, passes, pass_meta, image_width, image_height):
        raw_ocr = []
        for pass_name, _parameters, detections in passes:
            for detection in detections:
                score = float(detection['confidence'])
                raw_ocr.append({
                    'text': detection['text'],
                    'confidence': score,
                    'level': self.confidence_level(score),
                    'box': detection['box'],
                    'originalBox': self.original_box(
                        detection['box'], pass_meta[pass_name], image_width, image_height
                    ),
                    'originalCoordinateSpace': 'analyzer_input',
                    'sourcePass': pass_name,
                    'orientation': pass_meta[pass_name]['orientation'],
                    'coordinateSpace': pass_name,
                })
        return raw_ocr

    @staticmethod
    def spatial_overlap(a, b):
        # Polygon IoU avoids grouping nearby but separate dashboard markings.
        pa = cv2.convexHull(np.asarray(a, dtype=np.float32))
        pb = cv2.convexHull(np.asarray(b, dtype=np.float32))
        aa, ab = cv2.contourArea(pa), cv2.contourArea(pb)
        if min(aa, ab) <= 0:
            return 0.0
        intersection, _ = cv2.intersectConvexConvex(pa, pb)
        return max(0.0, min(1.0, intersection / (aa + ab - intersection)))

    def consolidate_ocr(self, raw_ocr):
        # Conservative complete-link grouping: no transitive overlap chains.
        # Keep numeric punctuation and case intact; normalize whitespace only.
        groups = []
        threshold = 0.50
        for idx in sorted(range(len(raw_ocr)), key=lambda i: (-raw_ocr[i]['confidence'], i)):
            item = raw_ocr[idx]
            matches = []
            for gi, members in enumerate(groups):
                if any(raw_ocr[j]['sourcePass'] == item['sourcePass'] for j in members):
                    continue
                score = min(
                    self.spatial_overlap(item['originalBox'], raw_ocr[j]['originalBox'])
                    for j in members
                )
                if score >= threshold:
                    matches.append((score, gi))
            if matches:
                groups[max(matches, key=lambda pair: (pair[0], -pair[1]))[1]].append(idx)
            else:
                groups.append([idx])
        result = []
        for gi, members in enumerate(groups):
            variants = {}
            for idx in members:
                item = raw_ocr[idx]
                text = ' '.join(item['text'].split())
                variants.setdefault(text, []).append(idx)
            candidates = []
            for text, indices in variants.items():
                scores = [raw_ocr[i]['confidence'] for i in indices]
                sources = sorted({raw_ocr[i]['sourcePass'] for i in indices})
                candidates.append({
                    'text': text,
                    'rawIndices': sorted(indices),
                    'sourcePasses': sources,
                    'passCount': len(sources),
                    'maxRecognitionScore': max(scores),
                    'meanRecognitionScore': round(sum(scores) / len(scores), 4),
                })
            candidates.sort(key=lambda c: (-c['passCount'], -c['maxRecognitionScore'], c['text']))
            result.append({
                'groupId': gi + 1,
                'originalBox': raw_ocr[members[0]]['originalBox'],
                'originalCoordinateSpace': 'analyzer_input',
                'rawIndices': sorted(members),
                'detectionCount': len(members),
                'hasConflict': len(candidates) > 1,
                'candidates': candidates,
            })
        return result

    def analyze(self, image):
        start = time.perf_counter()
        quality = assess(image)
        h, w = image.shape[:2]
        scale = min(1.0, 960 / max(w, h))
        base = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
        passes = []
        pass_meta = {}

        def record_meta(name, orientation, resized, variant):
            rh, rw = resized.shape[:2]
            ph, pw = variant.shape[:2]
            pass_meta[name] = {
                'orientation': orientation,
                'resizeWidth': rw,
                'resizeHeight': rh,
                'passWidth': pw,
                'passHeight': ph,
            }

        displays, detector_error = [], None
        detector_completed = False
        sufficient_cache = {}
        verify_early_exit = os.getenv('OCR_V2_VERIFY_EARLY_EXIT') == '1'

        def sufficient():
            key = (len(passes), tuple((tuple(d['box']), d['score']) for d in displays))
            if key in sufficient_cache:
                return sufficient_cache[key]
            raw = self.collect_raw_ocr(passes, pass_meta, w, h)
            groups = self.consolidate_ocr(raw)
            candidates, kind = semantic_candidates(groups, raw, pass_meta, image_height=h)
            annotate(candidates, raw, displays)
            validate(candidates, raw, groups, self.spatial_overlap)
            by_id = {g['groupId']: g for g in groups}
            for c in candidates:
                distance_confidence(c, raw, by_id[c['groupId']], kind == 'analog_dial_possible')
            refine_candidates(candidates, raw, groups, self.spatial_overlap, kind,
                              image=image if verify_early_exit else None)
            confirmed = confirm(candidates)
            result = 'odometer' in confirmed and not trip_evidence(raw, candidates, confirmed)[1]
            if result and verify_early_exit:
                odometer = confirmed['odometer']
                result = (odometer_decision(odometer)['state'] == 'accepted'
                          and odometer.get('identitySupported') is True
                          and (kind != 'analog_dial_possible'
                               or odometer.get('identity') == 'explicit_label'
                               or odometer.get('independentDigitsVerified') is True))
            sufficient_cache[key] = result
            return result

        chosen = base
        chosen_name = 'original'
        best_label_score = -1
        # Orientation search uses semantic evidence, never the largest number.
        orientations = ('original', 'cw', 'ccw', '180')
        rotation_frames = ((name, _rotate_if_needed(base, name)) for name in orientations)
        if os.getenv('OCR_V2_LAZY_ROTATIONS') != '1':
            rotation_frames = list(rotation_frames)
        for name, variant in rotation_frames:
            record_meta(name, name, base, variant)
            detections = self.engine.recognize(variant)
            params = extract(detections)
            passes.append((name, params, detections))
            label_score = sum(3 * float(d['confidence']) for d in detections if LABEL.search(d['text']))
            label_score += sum(
                float(d['confidence'])
                for d in detections
                if len(d['text'].strip()) >= 4 and d['confidence'] >= 0.75
            )
            if label_score > best_label_score:
                chosen, chosen_name, best_label_score = variant, name, label_score
            if params:
                chosen, chosen_name = variant, name
                break
        # Confirm semantic readings independently across preprocessing passes.
        enhanced = self.enhance(chosen, quality['lightingHeuristic'])
        record_meta('enhanced', chosen_name, base, enhanced)
        det = self.engine.recognize(enhanced)
        passes.append(('enhanced', extract(det), det))
        if not sufficient() and scale < 1:
            # Preserve original pixel information for small displays. Bounded
            # 1600px fallback rather than magnifying a discarded 960px image.
            s = min(1.0, 1600 / max(w, h))
            high = cv2.resize(image, None, fx=s, fy=s) if s < 1 else image
            high_unrotated = high
            high = _rotate_if_needed(high, chosen_name)
            record_meta('high_resolution', chosen_name, high_unrotated, high)
            det = self.engine.recognize(high)
            params = extract(det)
            passes.append(('high_resolution', params, det))
            if params:
                high_enhanced = self.enhance(high, quality['lightingHeuristic'])
                record_meta('high_resolution_enhanced', chosen_name, high_unrotated, high_enhanced)
                det = self.engine.recognize(high_enhanced)
                passes.append(('high_resolution_enhanced', extract(det), det))
        if self.detector is not None and not sufficient():
            try:
                displays = self.detector.detect(image)
                detector_completed = True
            except Exception as exc:
                detector_error = str(exc)
            for i, display in enumerate(displays[:2]):
                x, y, cw, ch = display['box']
                pad_x, pad_y = round(cw * 0.12), round(ch * 0.25)
                x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
                x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
                crop = image[y1:y2, x1:x2]
                if not crop.size:
                    continue
                factor = min(3.0, 960 / max(crop.shape[:2]))
                resized = cv2.resize(crop, (max(1, round(crop.shape[1] * factor)), max(1, round(crop.shape[0] * factor))))
                variant = _rotate_if_needed(resized, chosen_name)
                for suffix, frame in [('raw', variant), ('enhanced', self.enhance(variant, quality['lightingHeuristic']))]:
                    name = f'display_{i + 1}_{suffix}'
                    record_meta(name, chosen_name, resized, frame)
                    pass_meta[name]['crop'] = (x1, y1, x2 - x1, y2 - y1)
                    det = self.engine.recognize(frame)
                    passes.append((name, extract(det), det))
        # Recover small or clipped displays from the original image, not the base resize.
        if not sufficient():
            initial = self.collect_raw_ocr(passes, pass_meta, w, h)
            for i, (crop, bounds) in enumerate(candidate_regions(self.consolidate_ocr(initial), image)):
                name = f'targeted_crop_{i + 1}'
                record_meta(name, 'original', crop, crop)
                pass_meta[name]['crop'] = bounds
                det = self.engine.recognize(crop)
                passes.append((name, extract(det), det))
        if not sufficient():
            x1, x2, y1, y2 = int(w * 0.03), int(w * 0.97), int(h * 0.03), int(h * 0.97)
            crop = image[y1:y2, x1:x2]
            if crop.size:
                ch, cw = crop.shape[:2]
                factor = min(2.0, 1200 / max(ch, cw))
                resized = cv2.resize(crop, (max(1, round(cw * factor)), max(1, round(ch * factor))))
                variant = _rotate_if_needed(resized, chosen_name)
                variant = self.enhance(variant, quality['lightingHeuristic'])
                record_meta('center_recovery', chosen_name, resized, variant)
                pass_meta['center_recovery']['crop'] = (x1, y1, cw, ch)
                det = self.engine.recognize(variant)
                passes.append(('center_recovery', extract(det), det))
        raw_ocr = self.collect_raw_ocr(passes, pass_meta, w, h)
        is_digital_cluster = _skip_analog_deskew_for_digital() and _has_digital_cluster_context(raw_ocr)
        dashboard_type = 'unknown' if is_digital_cluster else ('analog_dial_possible' if dial_context(raw_ocr) else 'unknown')

        if dashboard_type in ('analog_dial', 'analog_dial_possible'):
            reuse_empty_detection = os.getenv('OCR_V2_REUSE_EMPTY_DETECTIONS') == '1' and detector_completed
            if not displays and self.detector is not None and not reuse_empty_detection:
                try:
                    displays = self.detector.detect(image)
                except Exception as exc:
                    detector_error = str(exc)
            if displays:
                bx, by, bw, bh = displays[0]['box']
                pad_x, pad_y = round(bw * 0.15), round(bh * 0.15)
                x1, y1 = max(0, bx - pad_x), max(0, by - pad_y)
                x2, y2 = min(w, bx + bw + pad_x), min(h, by + bh + pad_y)
            else:
                x1, y1, x2, y2 = int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)
            dial_crop = image[y1:y2, x1:x2]
            if dial_crop.size:
                det_analog, _ext_analog, applied_angle = deskew_and_read_analog(
                    dial_crop, self.engine.recognize, parse_odometer
                )
                if det_analog:
                    crop_h, crop_w = dial_crop.shape[:2]
                    mapped_det = _map_analog_deskew_detections(det_analog, crop_w, crop_h, applied_angle)
                    angle_label = 0.0 if abs(applied_angle) < 1e-6 else applied_angle
                    pass_name = f'analog_deskew_{angle_label:g}deg'
                    record_meta(pass_name, 'original', dial_crop, dial_crop)
                    pass_meta[pass_name]['crop'] = (x1, y1, crop_w, crop_h)
                    passes.append((pass_name, extract(mapped_det), mapped_det))
                    raw_ocr = self.collect_raw_ocr(passes, pass_meta, w, h)

        consolidated = self.consolidate_ocr(raw_ocr)

        candidates, dashboard_type = semantic_candidates(consolidated, raw_ocr, pass_meta, image_height=h)
        if _skip_analog_deskew_for_digital() and _has_digital_cluster_context(raw_ocr):
            dashboard_type = 'unknown'
        annotate(candidates, raw_ocr, displays)
        validate(candidates, raw_ocr, consolidated, self.spatial_overlap)
        groups_by_id = {g['groupId']: g for g in consolidated}
        for candidate in candidates:
            distance_confidence(
                candidate,
                raw_ocr,
                groups_by_id[candidate['groupId']],
                dashboard_type == 'analog_dial_possible',
            )
        refine_candidates(candidates, raw_ocr, consolidated, self.spatial_overlap, dashboard_type, image=image)
        candidates.sort(
            key=lambda c: (
                not c.get('suppressed'),
                c['identity'] == 'explicit_label',
                c['displaySupported'],
                c['confidence'],
                c['passCount'],
            ),
            reverse=True,
        )
        parameters = confirm(candidates)
        trip_state, trip_reasons = trip_evidence(raw_ocr, candidates, parameters)
        reasons = (
            [f'unconfirmed_{c["field"]}' for c in candidates if not c.get('suppressed') and c['field'] not in parameters]
            + [f'conflicting_{c["field"]}' for c in candidates if not c.get('suppressed') and c['unresolvedConflict'] and c['field'] not in parameters]
            + trip_reasons
        )
        # Tentative readings are intentionally separate from accepted parameters.
        return finalize({
            'displayDetections': displays,
            'detectorError': detector_error,
            'candidateParameters': candidates,
            'tripPresence': trip_state,
            'tripReasons': trip_reasons,
            'redoRequired': True,
            'analysisType': 'dashboard',
            'dashboardType': dashboard_type,
            'status': 'REDO',
            'parameters': parameters,
            'confidenceCalibration': 'heuristic_uncalibrated',
            'reasons': reasons,
            'quality': quality,
            'coordinateReference': {'space': 'analyzer_input', 'width': w, 'height': h},
            'processingTimeSec': round(time.perf_counter() - start, 3),
            'passes': [
                {'name': name, 'candidateFields': sorted(p), **pass_meta[name]}
                for name, p, _ in passes
            ],
            'rawOcr': raw_ocr,
            'rawOcrCount': len(raw_ocr),
            'consolidatedOcr': consolidated,
            'consolidatedOcrCount': len(consolidated),
            'conflictingOcrGroupCount': sum(g['hasConflict'] for g in consolidated),
            'mergedDetectionCount': len(raw_ocr) - len(consolidated),
            'ocrPassCount': len(passes),
        })
