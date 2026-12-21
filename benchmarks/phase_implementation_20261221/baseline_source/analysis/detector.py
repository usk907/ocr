"""Optional YOLO11 single-class display localization and candidate box evidence."""
import threading

import cv2
import numpy as np


class DisplayDetector:
    """OpenCV DNN ONNX wrapper for optional dashboard display detection."""

    def __init__(self, path, threshold=0.35):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.threshold = threshold
        self.lock = threading.Lock()

    def detect(self, image):
        h, w = image.shape[:2]
        s = min(640 / w, 640 / h)
        rw, rh = max(1, round(w * s)), max(1, round(h * s))
        x, y = (640 - rw) // 2, (640 - rh) // 2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[y : y + rh, x : x + rw] = cv2.resize(image, (rw, rh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (640, 640), swapRB=True)
        with self.lock:
            self.net.setInput(blob)
            out = self.net.forward()
        return self.decode(out, w, h, rw / w, rh / h, x, y, self.threshold)

    @staticmethod
    def decode(out, w, h, sx, sy, x, y, threshold):
        a = np.asarray(out)
        if a.ndim != 3 or a.shape[0] != 1 or a.shape[1] != 5:
            raise ValueError(f"Unexpected detector output {a.shape}")
        boxes, scores = [], []
        for cx, cy, bw, bh, score in a[0].T:
            if not np.isfinite([cx, cy, bw, bh, score]).all() or score < threshold:
                continue
            l = max(0, int((cx - bw / 2 - x) / sx))
            t = max(0, int((cy - bh / 2 - y) / sy))
            r = min(w, int(np.ceil((cx + bw / 2 - x) / sx)))
            b = min(h, int(np.ceil((cy + bh / 2 - y) / sy)))
            if r - l < 8 or b - t < 5:
                continue
            boxes.append([l, t, r - l, b - t])
            scores.append(float(score))
        if not boxes:
            return []
        ids = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.45)
        return [
            {"box": boxes[i], "score": scores[i]}
            for i in sorted(np.asarray(ids).reshape(-1), key=lambda i: -scores[i])[:3]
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
