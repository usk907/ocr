"""Optional supporting mechanical recognition using the locally evaluated weights."""
from functools import lru_cache
from pathlib import Path
import hashlib
import time
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

WEIGHT_SHA256 = "2f992ef69f80b2bc14d268ad24ffc57ab12628af35c09361ce21b76060cfc663"
WEIGHTS = Path(__file__).resolve().parents[1] / "experiments/specialized_ocr/wheels-v3.onnx"
# Apache-2.0. Original license and model card are in the experimental research directory.
# https://huggingface.co/oleost/visionstate-wheel-reader


@lru_cache(maxsize=1)
def wheel_session():
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != WEIGHT_SHA256:
        raise ValueError("VisionState weights do not match the evaluated artifact")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(WEIGHTS), sess_options=options, providers=["CPUExecutionProvider"])


def _tensor(crop, width):
    gray = crop.min(axis=2) if crop.ndim == 3 else crop
    image = Image.fromarray(gray).resize((width, 48), Image.Resampling.BILINEAR)
    return np.asarray(ImageOps.autocontrast(image, cutoff=1), dtype=np.float32)[None] / 255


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

