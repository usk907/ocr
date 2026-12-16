#!/usr/bin/env python3
"""Run a single CPU ONNX inference on one odometer crop."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    vocab = args.vocab.read_text(encoding="utf-8").strip()
    with Image.open(args.image) as im:
        gray = ImageOps.grayscale(im)
        width = max(4, int(round(gray.width * 32 / gray.height)))
        gray = gray.resize((width, 32), Image.Resampling.BILINEAR)
        pixels = np.asarray(gray, dtype=np.float32) / 127.5 - 1.0
    padded_width = ((width + 3) // 4) * 4
    tensor = np.ones((1, 1, 32, padded_width), dtype=np.float32)
    tensor[0, 0, :, :width] = pixels
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    log_probs = session.run(["log_probs"], {"images": tensor})[0]
    length = padded_width // 4
    ids = log_probs[:length, 0].argmax(axis=-1).tolist()
    blank = len(vocab)
    result, previous = [], None
    for index in ids:
        if index != previous and index != blank:
            result.append(vocab[index])
        previous = index
    print("".join(result))


if __name__ == "__main__":
    main()
