"""Bounded independent odometer proposals for paired shadow evaluation."""
import re
import time

import cv2
import numpy as np

from analysis.odometer_localization import inverse_transform_points, rectify_window, rotation_matrix
from parsers.odometer import parse_odometer


def collect_hybrid_proposals(source, detector, run_ocr, recognize, openocr=None, *, budget=5.0, limit=4):
    start = time.perf_counter()
    height, width = source.shape[:2]
    candidates, errors = [], []
    rotations = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180)
    for orientation, rotation in enumerate(rotations):
        if len(candidates) >= limit or time.perf_counter() - start >= budget:
            break
        frame = source if rotation is None else cv2.rotate(source, rotation)
        transform, _ = rotation_matrix(width, height, orientation)
        try:
            regions = detector.detect(frame)
        except Exception as exc:
            errors.append(type(exc).__name__)
            continue
        for region in regions[:2]:
            if len(candidates) >= limit or time.perf_counter() - start >= budget:
                break
            x, y, w, h = region['box']
            pad_x, pad_y = round(w * .14), round(h * .25)
            left, top = max(0, x - pad_x), max(0, y - pad_y)
            right, bottom = min(frame.shape[1], x + w + pad_x), min(frame.shape[0], y + h + pad_y)
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            record = {'orientation': orientation, 'detectorScore': region['score'], 'sourcePolygon':
                      inverse_transform_points([[left, top], [right - 1, top], [right - 1, bottom - 1], [left, bottom - 1]], transform).tolist(),
                      'requiresReview': True}
            candidates.append(record)
            try:
                evidence = {}
                detections = run_ocr(crop)
                fields = parse_odometer(detections, image=crop, evidence=evidence)
                pick = evidence.get('pick') or {}
                record['rapidReading'] = fields.get('odometer')
                record['labelled'] = bool(pick.get('from_odo_box'))
                if not pick.get('box'):
                    continue
                row = rectify_window(crop, pick['box'], left_pad=.10, right_pad=.14)
                if row is None:
                    row = rectify_window(crop, pick['box'], vertical_pad=0)
                if row is None or row.size == 0:
                    continue
                record['digitSourcePolygon'] = inverse_transform_points(np.asarray(pick['box']) + [left, top], transform).tolist()
                # The raw and alternate-polarity recognition outputs remain separate hypotheses.
                variants = [row, cv2.bitwise_not(row)]
                rapid = recognize(variants)
                record['rapidCropTexts'] = list(rapid.txts) if rapid.txts is not None else []
                if openocr is not None:
                    readings = openocr.recognize(variants)
                    for reading in readings:
                        text = reading['text'].replace(' ', '')
                        reading['numericText'] = text if re.fullmatch(r'\d+(?:\.\d+)?', text) else None
                    record['openocr'] = readings
            except Exception as exc:
                record['error'] = type(exc).__name__
    return {'candidates': candidates, 'errors': errors, 'seconds': round(time.perf_counter() - start, 3),
            'recognizer': 'OpenOCR CTC' if openocr is not None else 'RapidOCR'}
