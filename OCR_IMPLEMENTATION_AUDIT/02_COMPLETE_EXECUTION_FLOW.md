# Execution flow

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

1. Import main: instantiate RapidOCR, parser map, gamma LUTs; initialize optional display detector; register DashboardAnalyzer.
2. resolve_image_or_url: JSON url/image_url/imageUrl or multipart file/url; reject malformed/missing/dual form sources. Fetch HTTP(S), 15-second timeout, 20 MiB cap. Decode BGR and resize.
3. /analyze: width 960; retain original if resized and ≤4 million pixels. Determine day/night at grayscale mean 75. read_dashboard performs cardinal trials, optional enhancement and deskew, region recognition, km-window and short-drum recovery, experimental selection if enabled, validation, cropped fallback, optional shadow diagnostics. Additional recovery runs only if enabled/shadow environment flag.
4. Normalize trip aliases; build status; collect candidateParameters BEFORE clearing target fields on redo. Return extractedData and diagnostic/timing/source fields.
5. /v2/analyze: validate registry type, width cap 4096, post-resize 24-million-pixel limit; threadpool invokes analyzer. Assess quality; base scale; orientation search; enhanced/high-resolution/detector/targeted/center recovery; analog deskew; map coordinates; group OCR; build semantic candidates; annotate display support; validate/refine; confirm and finalize; format_response.

Function-by-function source spans for every parsed Python file are in function_index.json. Exact conditional execution and dependencies are recorded per row in CSV and report 04. No static call graph can establish runtime branch frequency.


analysis/pipeline.py:215-430
```python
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

        def sufficient():
            raw = self.collect_raw_ocr(passes, pass_meta, w, h)
            groups = self.consolidate_ocr(raw)
            candidates, kind = semantic_candidates(groups, raw, pass_meta, image_height=h)
            annotate(candidates, raw, displays)
            validate(candidates, raw, groups, self.spatial_overlap)
            by_id = {g['groupId']: g for g in groups}
            for c in candidates:
                distance_confidence(c, raw, by_id[c['groupId']], kind == 'analog_dial_possible')
            refine_candidates(candidates, raw, groups, self.spatial_overlap, kind)
            confirmed = confirm(candidates)
            return 'odometer' in confirmed and not trip_evidence(raw, candidates, confirmed)[1]

        chosen = base
        chosen_name = 'original'
        best_label_score = -1
        # Orientation search uses semantic evidence, never the largest number.
        for name, variant in [
            ('original', base),
            ('cw', cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)),
            ('ccw', cv2.rotate(base, cv2.ROTATE_90_COUNTERCLOCKWISE)),
            ('180', cv2.rotate(base, cv2.ROTATE_180)),
        ]:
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
            x1, x2, y1, y2 = int(w * 0.12), int(w * 0.88), int(h * 0.12), int(h * 0.85)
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
        dashboard_type = 'analog_dial_possible' if dial_context(raw_ocr) else 'unknown'

        if dashboard_type in ('analog_dial', 'analog_dial_possible'):
            if not displays and self.detector is not None:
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
```
