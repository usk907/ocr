"""Standalone lazy-loaded HTRNet (CNN + BiLSTM + CTC) secondary recognizer.

Architecture mirrors https://github.com/georgeretsi/HTR-best-practices/blob/main/models.py
for the trained 132-tensor (~7.37M params, 80 CTC classes = blank 0 + 79 chars) checkpoint:
  - CNN: Conv2d(1, 32, 7, stride=(4, 2), padding=3) + ReLU
         + [cnv1(64), cnv2(64)] + MaxPool(2, 2)
         + [cnv3(128), cnv4(128), cnv5(128)] + MaxPool(2, 2)
         + [cnv6(256), cnv7(256)]
         + vertical max-pool collapse to height 1
  - Top (CTCtopB): 3-layer BiLSTM (input=256, hidden=256, dropout=0.2)
                   + Linear(512, 80) main head
                   + Conv2d(256, 80, kernel=(1, 3), padding=(0, 1)) shortcut head

No weights are loaded at import time. torch is imported lazily inside load() so the
default production environment keeps working even if torch or checkpoint files are absent.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger("ocr.htr_shadow")

INPUT_HEIGHT = 128
INPUT_WIDTH = 1024
CNN_CFG: Tuple[Any, ...] = ((2, 64), "M", (3, 128), "M", (2, 256))
RNN_HIDDEN_SIZE = 256
RNN_LAYERS = 3
EXPECTED_VOCAB_SIZE = 79
EXPECTED_NUM_CLASSES = EXPECTED_VOCAB_SIZE + 1  # CTC blank index 0
EXPECTED_TENSOR_COUNT = 132
EXPECTED_PARAM_COUNT = 7_368_177
MAX_RAW_PIXELS = 4_000_000
MAX_BATCH_SIZE_HARD = 4


def _available_ram_mb() -> Optional[float]:
    """Best-effort available system RAM in MiB (None if platform probe unavailable)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullAvailPhys / (1024.0 * 1024.0)
        except Exception:
            pass
    return None


def load_classes(classes_path: str | Path, expected_size: int = EXPECTED_VOCAB_SIZE) -> List[str]:
    """Load exact character ordering from classes.npy without pickle execution."""
    path = Path(classes_path)
    if not path.is_file():
        raise FileNotFoundError(f"HTR classes file not found: {path}")
    arr = np.load(str(path), allow_pickle=False)
    if arr.ndim != 1:
        raise ValueError(f"classes.npy must be 1D, got shape {arr.shape}")
    classes = [str(item) for item in arr.tolist()]
    if len(classes) != expected_size:
        raise ValueError(
            f"classes.npy length mismatch: expected {expected_size} chars (excluding blank 0), "
            f"got {len(classes)}"
        )
    if len(set(classes)) != len(classes):
        raise ValueError("classes.npy contains duplicate character entries")
    if any(ch == "" for ch in classes):
        raise ValueError("classes.npy must not contain empty character entries")
    return classes


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp, axis=-1, keepdims=True), 1e-12)


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.maximum(np.sum(np.exp(shifted), axis=-1, keepdims=True), 1e-12))


def ctc_greedy_decode(logits: np.ndarray, classes: Sequence[str]) -> Dict[str, Any]:
    """Greedy CTC collapse over (T, C) logits or probabilities with blank index 0."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) array, got shape {logits.shape}")
    num_classes = len(classes) + 1
    if logits.shape[1] != num_classes:
        raise ValueError(f"Logit classes {logits.shape[1]} != len(classes)+1 ({num_classes})")

    probs = _softmax_np(logits.astype(np.float32, copy=False))
    indices = np.argmax(probs, axis=-1)
    max_probs = probs[np.arange(probs.shape[0]), indices]

    chars: List[str] = []
    kept_probs: List[float] = []
    prev = 0
    for idx, prob in zip(indices.tolist(), max_probs.tolist()):
        if idx != 0 and idx != prev:
            chars.append(classes[idx - 1])
            kept_probs.append(float(prob))
        prev = idx

    conf = float(sum(kept_probs) / len(kept_probs)) if kept_probs else 0.0
    return {
        "text": "".join(chars),
        "confidence": round(conf, 4),
        "decoder": "greedy",
        "token_count": len(chars),
    }


def ctc_beam_search_decode(
    logits: np.ndarray,
    classes: Sequence[str],
    beam_width: int = 5,
) -> Dict[str, Any]:
    """Prefix beam-search CTC decoder over (T, C) logits with blank index 0."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) array, got shape {logits.shape}")
    num_classes = len(classes) + 1
    if logits.shape[1] != num_classes:
        raise ValueError(f"Logit classes {logits.shape[1]} != len(classes)+1 ({num_classes})")

    bw = max(1, min(int(beam_width), 16))
    log_probs = _log_softmax_np(logits.astype(np.float32, copy=False))
    neg_inf = float("-inf")

    def log_add(a: float, b: float) -> float:
        if a == neg_inf:
            return b
        if b == neg_inf:
            return a
        if a > b:
            return a + float(np.log1p(np.exp(b - a)))
        return b + float(np.log1p(np.exp(a - b)))

    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, neg_inf)}
    for t in range(log_probs.shape[0]):
        step_lp = log_probs[t]
        top_ids = np.argsort(step_lp)[-min(num_classes, max(bw * 2, 8)):]
        if 0 not in top_ids:
            top_ids = np.append(top_ids, 0)

        next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}
        for prefix, (p_b, p_nb) in beams.items():
            total_prev = log_add(p_b, p_nb)
            for c_idx in top_ids.tolist():
                lp = float(step_lp[c_idx])
                if c_idx == 0:
                    nb_b, nb_nb = next_beams.get(prefix, (neg_inf, neg_inf))
                    next_beams[prefix] = (log_add(nb_b, total_prev + lp), nb_nb)
                    continue
                last = prefix[-1] if prefix else -1
                if c_idx == last:
                    # Repeated char without blank stays on same prefix
                    nb_b, nb_nb = next_beams.get(prefix, (neg_inf, neg_inf))
                    next_beams[prefix] = (nb_b, log_add(nb_nb, p_nb + lp))
                    # Repeated char after blank extends prefix
                    ext = prefix + (c_idx,)
                    eb_b, eb_nb = next_beams.get(ext, (neg_inf, neg_inf))
                    next_beams[ext] = (eb_b, log_add(eb_nb, p_b + lp))
                else:
                    ext = prefix + (c_idx,)
                    eb_b, eb_nb = next_beams.get(ext, (neg_inf, neg_inf))
                    next_beams[ext] = (eb_b, log_add(eb_nb, total_prev + lp))

        ranked = sorted(next_beams.items(), key=lambda kv: log_add(kv[1][0], kv[1][1]), reverse=True)
        beams = dict(ranked[:bw])

    best_prefix, (best_pb, best_pnb) = max(beams.items(), key=lambda kv: log_add(kv[1][0], kv[1][1]))
    best_lp = log_add(best_pb, best_pnb)
    length = max(1, log_probs.shape[0])
    conf = float(np.exp(max(-30.0, best_lp / length)))
    text = "".join(classes[i - 1] for i in best_prefix)
    return {
        "text": text,
        "confidence": round(conf, 4),
        "decoder": f"beam_{bw}",
        "token_count": len(best_prefix),
    }


def preprocess_htr_image(
    image: Any,
    target_height: int = INPUT_HEIGHT,
    target_width: int = INPUT_WIDTH,
) -> np.ndarray:
    """Convert crop to grayscale (1, 128, 1024) float32 matching HTRNet training.

    Preserves aspect ratio and centers vertically on white background (value 255 -> 0.0
    after `1.0 - image / 255.0`). Avoids double-normalizing float images already in [0, 1].
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid or empty image array")
    if image.ndim not in (2, 3):
        raise ValueError(f"Unsupported image rank: {image.ndim}")
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Image must have positive dimensions")
    if h * w > MAX_RAW_PIXELS:
        raise ValueError(f"Image exceeds max pixel limit ({h * w} > {MAX_RAW_PIXELS})")
    if not np.isfinite(image.astype(np.float32, copy=False)).all():
        raise ValueError("Image contains NaN or Inf values")

    # Convert to single-channel grayscale
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0]
        elif channels == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        gray = image

    # Handle uint8 [0..255] vs float [0..255] vs pre-normalized float [0..1] safely
    if np.issubdtype(gray.dtype, np.floating):
        gmax = float(np.max(gray))
        gmin = float(np.min(gray))
        if gmin >= 0.0 and gmax <= 1.0:
            # Already scaled to [0, 1]; scale back to [0, 255] once for uniform padding/resize
            # rather than dividing by 255 a second time.
            gray_255 = (gray * 255.0).astype(np.float32)
        else:
            gray_255 = np.clip(gray, 0.0, 255.0).astype(np.float32)
    elif gray.dtype == np.uint8:
        gray_255 = gray.astype(np.float32)
    else:
        gray_255 = np.clip(gray.astype(np.float32), 0.0, 255.0)

    scale = min(target_height / float(h), target_width / float(w))
    new_w = max(1, min(target_width, int(round(w * scale))))
    new_h = max(1, min(target_height, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray_255, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_height, target_width), 255.0, dtype=np.float32)
    y_off = (target_height - new_h) // 2
    canvas[y_off : y_off + new_h, :new_w] = resized

    normalized = 1.0 - canvas / 255.0
    normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)
    return normalized[np.newaxis, :, :]


def _build_htrnet_module(torch_mod: Any, nn_mod: Any, F_mod: Any, nclasses: int = EXPECTED_NUM_CLASSES):
    """Instantiate exact HTRNet matching georgeretsi/HTR-best-practices/models.py."""

    class BasicBlock(nn_mod.Module):
        expansion = 1

        def __init__(self, in_planes: int, planes: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn_mod.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn_mod.BatchNorm2d(planes)
            self.conv2 = nn_mod.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn_mod.BatchNorm2d(planes)
            self.shortcut = nn_mod.Sequential()
            if stride != 1 or in_planes != self.expansion * planes:
                self.shortcut = nn_mod.Sequential(
                    nn_mod.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                    nn_mod.BatchNorm2d(self.expansion * planes),
                )

        def forward(self, x):
            out = F_mod.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = out + self.shortcut(x)
            return F_mod.relu(out)

    class CNN(nn_mod.Module):
        def __init__(self, cnn_cfg: Sequence[Any]):
            super().__init__()
            self.k = 1
            self.features = nn_mod.ModuleList([nn_mod.Conv2d(1, 32, 7, [4, 2], 3), nn_mod.ReLU()])
            in_channels = 32
            cntm = 0
            cnt = 1
            for m in cnn_cfg:
                if m == "M":
                    self.features.add_module("mxp" + str(cntm), nn_mod.MaxPool2d(kernel_size=2, stride=2))
                    cntm += 1
                else:
                    for _ in range(int(m[0])):
                        planes = int(m[1])
                        self.features.add_module("cnv" + str(cnt), BasicBlock(in_channels, planes))
                        in_channels = planes
                        cnt += 1

        def forward(self, x):
            y = x
            for module in self.features:
                y = module(y)
            return F_mod.max_pool2d(y, [y.size(2), self.k], stride=[y.size(2), 1], padding=[0, self.k // 2])

    class CTCtopB(nn_mod.Module):
        def __init__(self, input_size: int, hidden: int, num_layers: int, num_classes: int):
            super().__init__()
            self.rec = nn_mod.LSTM(input_size, hidden, num_layers=num_layers, bidirectional=True, dropout=0.2)
            self.fnl = nn_mod.Sequential(nn_mod.Dropout(0.5), nn_mod.Linear(2 * hidden, num_classes))
            self.cnn = nn_mod.Sequential(
                nn_mod.Dropout(0.5),
                nn_mod.Conv2d(input_size, num_classes, kernel_size=(1, 3), stride=1, padding=(0, 1)),
            )

        def forward(self, x):
            y = x.permute(2, 3, 0, 1)[0]
            y = self.rec(y)[0]
            y = self.fnl(y)
            return y, self.cnn(x).permute(2, 3, 0, 1)[0]

    class HTRNet(nn_mod.Module):
        def __init__(self, num_classes: int):
            super().__init__()
            self.features = CNN(CNN_CFG)
            self.top = CTCtopB(CNN_CFG[-1][-1], RNN_HIDDEN_SIZE, RNN_LAYERS, num_classes)

        def forward(self, x):
            return self.top(self.features(x))

    return HTRNet(nclasses)


def validate_checkpoint_only(model_path: str | Path, device: str = "cpu") -> Dict[str, Any]:
    """Validate checkpoint schema and forward-pass shape without requiring classes.npy."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"HTR checkpoint not found: {path}")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    raw = torch.load(str(path), map_location=device, weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError("Unsupported checkpoint format: expected dict/state_dict")
    state_dict = raw.get("state_dict") or raw.get("model_state_dict") or raw
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint state_dict is not a dict")
    if len(state_dict) != EXPECTED_TENSOR_COUNT:
        raise ValueError(f"Expected {EXPECTED_TENSOR_COUNT} tensors, got {len(state_dict)}")
    total_params = sum(v.numel() for v in state_dict.values() if hasattr(v, "numel"))
    if total_params != EXPECTED_PARAM_COUNT:
        raise ValueError(f"Expected {EXPECTED_PARAM_COUNT} parameters, got {total_params}")

    model = _build_htrnet_module(torch, nn, F, nclasses=EXPECTED_NUM_CLASSES)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    with torch.inference_mode():
        dummy = torch.zeros((1, 1, INPUT_HEIGHT, INPUT_WIDTH), dtype=torch.float32)
        rnn_out, cnn_out = model(dummy)
    return {
        "valid": True,
        "checkpoint": str(path),
        "num_tensors": len(state_dict),
        "total_params": total_params,
        "rnn_output_shape": list(rnn_out.shape),
        "cnn_output_shape": list(cnn_out.shape),
        "expected_vocab_size": EXPECTED_VOCAB_SIZE,
    }


class HTRRecognizer:
    """Lazy, thread-safe CPU recognizer wrapping the fine-tuned HTRNet checkpoint."""

    def __init__(
        self,
        model_path: str | Path,
        classes_path: str | Path,
        device: str = "cpu",
        decoder: str = "greedy",
        beam_width: int = 5,
        max_batch_size: int = 2,
        timeout_seconds: float = 10.0,
        num_threads: int = 1,
        min_available_ram_mb: int = 200,
    ):
        self.model_path = Path(model_path)
        self.classes_path = Path(classes_path)
        self.device = device
        self.decoder = decoder if decoder in ("greedy", "beam") else "greedy"
        self.beam_width = max(1, min(int(beam_width), 16))
        self.max_batch_size = max(1, min(int(max_batch_size), MAX_BATCH_SIZE_HARD))
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self.num_threads = max(1, int(num_threads))
        self.min_available_ram_mb = max(0, int(min_available_ram_mb))

        self._lock = threading.Lock()
        self._model = None
        self._torch = None
        self.classes: Optional[List[str]] = None
        self.load_error: Optional[str] = None
        self.loaded = False

    def load(self) -> bool:
        with self._lock:
            if self.loaded:
                return True
            try:
                classes = load_classes(self.classes_path, expected_size=EXPECTED_VOCAB_SIZE)
                if not self.model_path.is_file():
                    raise FileNotFoundError(f"HTR checkpoint not found: {self.model_path}")
                avail_mb = _available_ram_mb()
                if self.min_available_ram_mb > 0 and avail_mb is not None and avail_mb < self.min_available_ram_mb:
                    raise MemoryError(
                        f"Insufficient free RAM for HTRNet ({avail_mb:.1f} MiB < {self.min_available_ram_mb} MiB)"
                    )
                import torch
                import torch.nn as nn
                import torch.nn.functional as F

                torch.set_num_threads(self.num_threads)
                try:
                    torch.set_num_interop_threads(1)
                except RuntimeError:
                    pass

                raw = torch.load(str(self.model_path), map_location=self.device, weights_only=True)
                if not isinstance(raw, dict):
                    raise ValueError("Unsupported checkpoint format: expected state_dict dict")
                state_dict = raw.get("state_dict") or raw.get("model_state_dict") or raw
                if not isinstance(state_dict, dict):
                    raise ValueError("Checkpoint state_dict is not a dict")
                if len(state_dict) != EXPECTED_TENSOR_COUNT:
                    raise ValueError(
                        f"Unsupported HTRNet checkpoint tensor count: {len(state_dict)} != {EXPECTED_TENSOR_COUNT}"
                    )
                nclasses = len(classes) + 1
                fnl_w = state_dict.get("top.fnl.1.weight")
                cnn_w = state_dict.get("top.cnn.1.weight")
                if fnl_w is None or cnn_w is None:
                    raise ValueError("Checkpoint missing CTCtopB output heads")
                if int(fnl_w.shape[0]) != nclasses or int(cnn_w.shape[0]) != nclasses:
                    raise ValueError(
                        f"Vocab mismatch: checkpoint outputs ({int(fnl_w.shape[0])}, {int(cnn_w.shape[0])}) "
                        f"!= len(classes)+1 ({nclasses})"
                    )

                model = _build_htrnet_module(torch, nn, F, nclasses=nclasses)
                model.load_state_dict(state_dict, strict=True)
                model.to(self.device)
                model.eval()

                self._torch = torch
                self._model = model
                self.classes = classes
                self.loaded = True
                self.load_error = None
                return True
            except Exception as exc:
                self._model = None
                self._torch = None
                self.classes = None
                self.loaded = False
                self.load_error = f"{type(exc).__name__}: {exc}"
                logger.warning("HTRNet unavailable: %s", self.load_error)
                return False

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._torch = None
            self.classes = None
            self.loaded = False
            gc.collect()

    def preprocess(self, image: Any) -> np.ndarray:
        return preprocess_htr_image(image, INPUT_HEIGHT, INPUT_WIDTH)

    def _decode_logits(self, logits_np: np.ndarray) -> Dict[str, Any]:
        if self.decoder == "beam":
            return ctc_beam_search_decode(logits_np, self.classes, beam_width=self.beam_width)
        return ctc_greedy_decode(logits_np, self.classes)

    def recognize(self, image: Any, *, timeout_seconds: Optional[float] = None) -> Dict[str, Any]:
        return self.recognize_batch([image], timeout_seconds=timeout_seconds)[0]

    def recognize_batch(
        self,
        images: Sequence[Any],
        *,
        timeout_seconds: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if not images:
            return []
        t0 = time.perf_counter()
        budget = self.timeout_seconds if timeout_seconds is None else max(0.1, float(timeout_seconds))

        if not self.loaded and not self.load():
            return [
                {
                    "text": "",
                    "confidence": 0.0,
                    "decoder": self.decoder,
                    "elapsed_ms": 0.0,
                    "error": self.load_error or "htr_not_loaded",
                }
                for _ in images
            ]

        results: List[Dict[str, Any]] = [
            {"text": "", "confidence": 0.0, "decoder": self.decoder, "elapsed_ms": 0.0, "error": "pending"}
            for _ in images
        ]
        valid_items: List[Tuple[int, np.ndarray]] = []
        for idx, img in enumerate(images):
            try:
                valid_items.append((idx, self.preprocess(img)))
            except Exception as exc:
                results[idx] = {
                    "text": "",
                    "confidence": 0.0,
                    "decoder": self.decoder,
                    "elapsed_ms": 0.0,
                    "error": f"preprocess_error: {type(exc).__name__}: {exc}",
                }

        with self._lock:
            if not self.loaded or self._model is None or self._torch is None or self.classes is None:
                err = self.load_error or "htr_unloaded"
                for idx, _ in valid_items:
                    results[idx]["error"] = err
                return results
            torch = self._torch
            model = self._model
            for start in range(0, len(valid_items), self.max_batch_size):
                if time.perf_counter() - t0 >= budget:
                    for idx, _ in valid_items[start:]:
                        results[idx]["error"] = "timeout"
                    break
                chunk = valid_items[start : start + self.max_batch_size]
                batch_t0 = time.perf_counter()
                try:
                    batch_np = np.stack([arr for _, arr in chunk], axis=0)
                    tensor = torch.from_numpy(batch_np).to(self.device)
                    with torch.inference_mode():
                        rnn_logits, cnn_logits = model(tensor)
                        rnn_np = rnn_logits.detach().cpu().numpy()
                        cnn_np = cnn_logits.detach().cpu().numpy()
                    per_item_ms = round((time.perf_counter() - batch_t0) * 1000.0 / len(chunk), 2)
                    for b_i, (orig_idx, _) in enumerate(chunk):
                        decoded = self._decode_logits(rnn_np[:, b_i, :])
                        shortcut = ctc_greedy_decode(cnn_np[:, b_i, :], self.classes)
                        decoded["cnn_shortcut_text"] = shortcut["text"]
                        decoded["elapsed_ms"] = per_item_ms
                        decoded["error"] = None
                        results[orig_idx] = decoded
                    del tensor, rnn_logits, cnn_logits
                except Exception as exc:
                    err = f"inference_error: {type(exc).__name__}: {exc}"
                    for orig_idx, _ in chunk:
                        results[orig_idx]["error"] = err
        return results


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: Optional[HTRRecognizer] = None
_SINGLETON_KEY: Optional[Tuple[Any, ...]] = None


def get_htr_recognizer() -> HTRRecognizer:
    """Return shared lazy HTRRecognizer configured via environment variables."""
    from server_config import (
        HTR_CLASSES_PATH,
        HTR_CPU_THREADS,
        HTR_DECODER,
        HTR_DEVICE,
        HTR_INFERENCE_TIMEOUT_SECONDS,
        HTR_MAX_BATCH_SIZE,
        HTR_MIN_AVAILABLE_RAM_MB,
        HTR_MODEL_PATH,
    )

    key = (
        HTR_MODEL_PATH,
        HTR_CLASSES_PATH,
        HTR_DEVICE,
        HTR_DECODER,
        HTR_MAX_BATCH_SIZE,
        HTR_INFERENCE_TIMEOUT_SECONDS,
        HTR_CPU_THREADS,
        HTR_MIN_AVAILABLE_RAM_MB,
    )
    global _SINGLETON, _SINGLETON_KEY
    with _SINGLETON_LOCK:
        if _SINGLETON is None or _SINGLETON_KEY != key:
            _SINGLETON = HTRRecognizer(
                model_path=HTR_MODEL_PATH,
                classes_path=HTR_CLASSES_PATH,
                device=HTR_DEVICE,
                decoder=HTR_DECODER,
                max_batch_size=HTR_MAX_BATCH_SIZE,
                timeout_seconds=HTR_INFERENCE_TIMEOUT_SECONDS,
                num_threads=HTR_CPU_THREADS,
                min_available_ram_mb=HTR_MIN_AVAILABLE_RAM_MB,
            )
            _SINGLETON_KEY = key
        return _SINGLETON


def crop_quad_line(image: np.ndarray, box: Sequence[Sequence[float]], pad_frac: float = 0.08) -> Optional[np.ndarray]:
    """Extract a perspective-rectified text-line crop from a 4-point OCR box."""
    if image is None or image.size == 0 or not box:
        return None
    pts = np.asarray(box, dtype=np.float32)
    h_img, w_img = image.shape[:2]
    if pts.shape == (4, 2):
        w = max(float(np.linalg.norm(pts[1] - pts[0])), float(np.linalg.norm(pts[2] - pts[3])))
        h = max(float(np.linalg.norm(pts[3] - pts[0])), float(np.linalg.norm(pts[2] - pts[1])))
        if w < 8 or h < 8:
            return None
        pad_x = max(2.0, w * pad_frac)
        pad_y = max(2.0, h * pad_frac)
        ux = (pts[1] - pts[0]) / max(float(np.linalg.norm(pts[1] - pts[0])), 1e-6)
        uy = (pts[3] - pts[0]) / max(float(np.linalg.norm(pts[3] - pts[0])), 1e-6)
        src = np.array(
            [
                pts[0] - ux * pad_x - uy * pad_y,
                pts[1] + ux * pad_x - uy * pad_y,
                pts[2] + ux * pad_x + uy * pad_y,
                pts[3] - ux * pad_x + uy * pad_y,
            ],
            dtype=np.float32,
        )
        out_w = max(8, min(1600, int(round(w + 2 * pad_x))))
        out_h = max(8, min(256, int(round(h + 2 * pad_y))))
        dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        return cv2.warpPerspective(
            image,
            cv2.getPerspectiveTransform(src, dst),
            (out_w, out_h),
            borderMode=cv2.BORDER_REPLICATE,
        )
    xs = np.clip(pts[:, 0], 0, w_img)
    ys = np.clip(pts[:, 1], 0, h_img)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image[y1:y2, x1:x2]


def select_handwriting_candidates(
    lines: Sequence[Dict[str, Any]],
    image_shape: Tuple[int, ...],
    *,
    bill_type: str = "auto",
    max_regions: int = 8,
) -> List[Dict[str, Any]]:
    """Heuristic candidate-line selector for experimental HTRNet shadow evaluation.

    NOTE: RapidOCR confidence does NOT reliably classify handwriting vs printed text.
    This heuristic only bounds which text-line crops enter the HTRNet shadow branch:
      - Requires a valid OCR box and crop height >= 12 px (excluding huge >35% page blocks).
      - When caller supplies bill_type='written', inspects up to `max_regions` lines
        ordered lowest RapidOCR confidence first.
      - Otherwise inspects only uncertain/low-confidence lines (conf < 0.88) so clear
        printed text is not wasted on CPU inference.
    """
    h_img = int(image_shape[0]) if image_shape else 0
    picked: List[Tuple[float, Dict[str, Any]]] = []
    for line in lines:
        box = line.get("box")
        if not box:
            continue
        pts = np.asarray(box, dtype=np.float32)
        bw = float(pts[:, 0].max() - pts[:, 0].min())
        bh = float(pts[:, 1].max() - pts[:, 1].min())
        if bh < 12 or bw < 16:
            continue
        if h_img > 0 and bh > h_img * 0.35:
            continue
        conf = line.get("confidence")
        conf_f = float(conf) if isinstance(conf, (int, float)) else 0.0
        if bill_type != "written" and conf_f >= 0.88:
            continue
        picked.append((conf_f, line))

    picked.sort(key=lambda pair: pair[0])
    return [line for _, line in picked[:max(0, int(max_regions))]]


def log_htr_comparison(payload: Dict[str, Any], log_path: Optional[str] = None) -> None:
    """Write structured shadow comparison record without affecting API responses."""
    record = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **payload}
    encoded = json.dumps(record, ensure_ascii=False)
    logger.info("HTR_SHADOW %s", encoded)
    if log_path:
        try:
            target = Path(log_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(encoded + "\n")
        except Exception as exc:
            logger.debug("Failed to append HTR shadow log: %s", type(exc).__name__)


def run_bill_htr_shadow(
    image: np.ndarray,
    lines: Sequence[Dict[str, Any]],
    *,
    bill_type: str = "auto",
    page_number: int = 1,
    recognizer: Optional[HTRRecognizer] = None,
    log_path: Optional[str] = None,
    max_regions: int = 8,
) -> Dict[str, Any]:
    """Run non-destructive HTRNet shadow recognition on candidate bill OCR boxes."""
    t0 = time.perf_counter()
    candidates = select_handwriting_candidates(lines, image.shape, bill_type=bill_type, max_regions=max_regions)
    if not candidates:
        return {"pipeline": "bill", "page_number": page_number, "comparisons": [], "elapsed_ms": 0.0}

    crops: List[np.ndarray] = []
    kept: List[Dict[str, Any]] = []
    for line in candidates:
        crop = crop_quad_line(image, line.get("box") or [])
        if crop is not None and crop.size > 0:
            crops.append(crop)
            kept.append(line)

    if not crops:
        return {"pipeline": "bill", "page_number": page_number, "comparisons": [], "elapsed_ms": 0.0}

    rec = recognizer or get_htr_recognizer()
    preds = rec.recognize_batch(crops)
    comparisons = []
    for line, pred in zip(kept, preds):
        rapid_txt = str(line.get("text", ""))
        comparisons.append({
            "box": line.get("box"),
            "rapid_text": rapid_txt,
            "rapid_confidence": line.get("confidence"),
            "htr_text": pred.get("text", ""),
            "htr_confidence": pred.get("confidence", 0.0),
            "htr_decoder": pred.get("decoder"),
            "htr_error": pred.get("error"),
            "exact_match": bool(pred.get("error") is None and pred.get("text", "") == rapid_txt),
        })

    summary = {
        "pipeline": "bill",
        "page_number": page_number,
        "bill_type_requested": bill_type,
        "candidate_count": len(comparisons),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "comparisons": comparisons,
    }
    log_htr_comparison(summary, log_path=log_path)
    return summary


def run_odometer_htr_shadow(
    crop: Optional[np.ndarray],
    *,
    existing_reading: Any = None,
    existing_text: str = "",
    existing_confidence: Optional[float] = None,
    dashboard_type: str = "unknown",
    recognizer: Optional[HTRRecognizer] = None,
    log_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run non-destructive HTRNet shadow comparison on a suitable odometer display crop.

    Skips analog dial interpretation (model trained on English handwriting, not dials).
    """
    if dashboard_type in ("analog_dial", "analog_dial_possible"):
        summary = {
            "pipeline": "odometer",
            "skipped": True,
            "reason": "analog_dial_excluded",
            "existing_reading": existing_reading,
        }
        log_htr_comparison(summary, log_path=log_path)
        return summary
    if crop is None or crop.size == 0:
        summary = {
            "pipeline": "odometer",
            "skipped": True,
            "reason": "no_display_crop",
            "existing_reading": existing_reading,
        }
        log_htr_comparison(summary, log_path=log_path)
        return summary

    rec = recognizer or get_htr_recognizer()
    pred = rec.recognize(crop)
    htr_raw = pred.get("text", "")
    htr_numeric = re.sub(r"\s+", "", htr_raw)
    summary = {
        "pipeline": "odometer",
        "skipped": False,
        "dashboard_type": dashboard_type,
        "existing_reading": existing_reading,
        "existing_text": existing_text,
        "existing_confidence": existing_confidence,
        "htr_text": htr_raw,
        "htr_numeric_candidate": htr_numeric if re.fullmatch(r"\d+(?:\.\d+)?", htr_numeric) else None,
        "htr_confidence": pred.get("confidence", 0.0),
        "htr_decoder": pred.get("decoder"),
        "htr_error": pred.get("error"),
        "elapsed_ms": pred.get("elapsed_ms", 0.0),
    }
    log_htr_comparison(summary, log_path=log_path)
    return summary
