from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"path", "reading"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Manifest must have path and reading columns and at least one row")
    return rows


def normalize_reading(value: str) -> str:
    text = str(value).strip().replace(",", "").replace(" ", "")
    if text.count(".") > 1 or not text or any(c not in "0123456789." for c in text):
        raise ValueError(f"Unsupported reading label: {value!r}")
    if text.startswith(".") or text.endswith("."):
        raise ValueError(f"Decimal point must have digits on both sides: {value!r}")
    return text


class OdometerDataset(Dataset):
    def __init__(self, manifest: str | Path, image_root: str | Path | None = None,
                 image_height: int = 32, max_width: int = 320, vocab: str = "0123456789."):
        self.rows = read_manifest(manifest)
        self.base = Path(image_root) if image_root else Path(manifest).resolve().parent
        self.height, self.max_width, self.vocab = image_height, max_width, vocab

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        label = normalize_reading(row["reading"])
        if any(ch not in self.vocab for ch in label):
            raise ValueError(f"Label {label!r} contains a token outside vocab {self.vocab!r}")
        path = Path(row["path"])
        if not path.is_absolute():
            path = self.base / path
        with Image.open(path) as source:
            image = ImageOps.grayscale(source)
            scale = self.height / image.height
            width = max(4, min(self.max_width, int(round(image.width * scale))))
            image = image.resize((width, self.height), Image.Resampling.BILINEAR)
            pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        return {
            "image": torch.from_numpy(pixels).unsqueeze(0),
            "width": width,
            "label": label,
            "path": str(path),
        }


def collate_batch(items: list[dict[str, Any]], vocab: str) -> dict[str, Any]:
    max_width = int(math.ceil(max(item["width"] for item in items) / 4) * 4)
    image_height = int(items[0]["image"].shape[-2])
    batch = torch.ones((len(items), 1, image_height, max_width), dtype=torch.float32)
    widths = torch.tensor([item["width"] for item in items], dtype=torch.long)
    targets: list[int] = []
    target_lengths: list[int] = []
    for row, item in enumerate(items):
        image = item["image"]
        batch[row, :, :, :image.shape[-1]] = image
        encoded = [vocab.index(ch) for ch in item["label"]]
        targets.extend(encoded)
        target_lengths.append(len(encoded))
    return {
        "images": batch,
        "widths": widths,
        "targets": torch.tensor(targets, dtype=torch.long),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "labels": [item["label"] for item in items],
        "paths": [item["path"] for item in items],
    }
