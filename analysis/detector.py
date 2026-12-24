"""Optional ONNX display localization with explicitly selected output layouts."""
import os
import threading

import cv2
import numpy as np


class DisplayDetector:
    """OpenCV DNN ONNX wrapper for optional dashboard display detection."""

    def __init__(self, path, threshold=0.35, *, output_format='raw_xywh', class_ids=(0,),
                 input_size=640, nms_threshold=0.45, limit=3):
        if output_format not in ('raw_xywh', 'end_to_end_xyxy'):
            raise ValueError('Unsupported display detector output format')
        if not 0 < threshold <= 1 or not 0 < nms_threshold <= 1 or input_size <= 0 or limit <= 0:
            raise ValueError('Invalid display detector configuration')
        if not class_ids or min(class_ids) < 0:
            raise ValueError('Display detector needs nonnegative odometer class IDs')
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.threshold = threshold
        self.output_format = output_format
        self.class_ids = frozenset(class_ids)
        self.input_size = input_size
        self.nms_threshold = nms_threshold
        self.limit = limit
        self.lock = threading.Lock()

    def detect(self, image):
        h, w = image.shape[:2]
        size = self.input_size
        s = min(size / w, size / h)
        rw, rh = max(1, round(w * s)), max(1, round(h * s))
        x, y = (size - rw) // 2, (size - rh) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[y : y + rh, x : x + rw] = cv2.resize(image, (rw, rh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True)
        with self.lock:
            self.net.setInput(blob)
            out = self.net.forward()
        return self.decode(out, w, h, rw / w, rh / h, x, y, self.threshold,
                           output_format=self.output_format, class_ids=self.class_ids,
                           nms_threshold=self.nms_threshold, limit=self.limit)

    @staticmethod
    def decode(out, w, h, sx, sy, x, y, threshold, *, output_format='raw_xywh',
               class_ids=(0,), nms_threshold=0.45, limit=3):
        a = np.asarray(out)
        if a.ndim != 3 or a.shape[0] != 1:
            raise ValueError(f"Unexpected detector output {a.shape}")
        if output_format == 'raw_xywh' and a.shape[1] >= 5:
            if max(class_ids) >= a.shape[1] - 4:
                raise ValueError('Configured class ID is absent from detector output')
            rows = a[0].T
            if os.getenv('OCR_DETECTOR_PREFILTER') == '1':
                # Keep row order and the original scalar decode/NMS for survivors.
                # A row below threshold for every class cannot survive decoding.
                rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4:].max(axis=1) >= threshold)]
            predictions = []
            for row in rows:
                if not np.isfinite(row).all():
                    continue
                cx, cy, bw, bh = row[:4]
                cls = int(np.argmax(row[4:]))
                predictions.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, row[4 + cls], cls))
        elif output_format == 'end_to_end_xyxy' and a.shape[2] == 6:
            predictions = a[0]
        else:
            raise ValueError(f'Output {a.shape} is incompatible with {output_format}')
        boxes, scores, classes = [], [], []
        for left, top, right, bottom, score, cls in predictions:
            if (not np.isfinite([left, top, right, bottom, score, cls]).all()
                    or score < threshold or score > 1 or int(cls) != cls or int(cls) not in class_ids):
                continue
            l = max(0, int((left - x) / sx))
            t = max(0, int((top - y) / sy))
            r = min(w, int(np.ceil((right - x) / sx)))
            b = min(h, int(np.ceil((bottom - y) / sy)))
            if r - l < 8 or b - t < 5:
                continue
            boxes.append([l, t, r - l, b - t])
            scores.append(float(score))
            classes.append(int(cls))
        if not boxes:
            return []
        ids = cv2.dnn.NMSBoxes(boxes, scores, threshold, nms_threshold)
        return [
            {"box": boxes[i], "score": scores[i], "classId": classes[i]}
            for i in sorted(np.asarray(ids).reshape(-1), key=lambda i: -scores[i])[:limit]
        ]


def annotate(candidates, raw, displays):
    """Display location is evidence, not proof of odometer identity."""
    for c in candidates:
        hits = []
        for i in c.get("rawIndices", []):
            box = raw[i]["originalBox"]
            xs, ys = zip(*box)
            l, t, r, b = min(xs), min(ys), max(xs), max(ys)
            area = max(1, (r - l) * (b - t))
            for d in displays:
                x, y, w, h = d["box"]
                overlap = max(0, min(r, x + w) - max(l, x)) * max(0, min(b, y + h) - max(t, y)) / area
                if overlap >= 0.8:
                    hits.append(d["score"])
        c["displayScore"] = max(hits, default=0.0)
        c["displaySupported"] = bool(hits)
    candidates.sort(
        key=lambda c: (
            c["identity"] == "explicit_label",
            c["displaySupported"],
            c["confidence"],
            c["passCount"],
        ),
        reverse=True,
    )
    return candidates
