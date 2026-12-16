#!/usr/bin/env python3
"""Evaluate a checkpoint on one explicitly selected manifest (normally test.csv)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from odocr.data import OdometerDataset, collate_batch
from odocr.metrics import summarize_pairs
from odocr.model import OdometerCRNN, greedy_decode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocab = state.get("vocab", state.get("config", {}).get("vocab", "0123456789."))
    model = OdometerCRNN(vocab).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    dataset = OdometerDataset(args.manifest, args.image_root, vocab=vocab)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        collate_fn=partial(collate_batch, vocab=vocab))
    expected, predicted, paths = [], [], []
    total_loss = 0.0
    criterion = nn.CTCLoss(blank=model.blank_index, zero_infinity=True)
    with torch.no_grad():
        for batch in loader:
            images, widths = batch["images"].to(device), batch["widths"].to(device)
            lengths = model.output_lengths(widths)
            logits = model(images)
            loss = criterion(logits.float(), batch["targets"].to(device), lengths,
                             batch["target_lengths"].to(device))
            total_loss += float(loss.item()) * len(batch["labels"])
            predicted.extend(greedy_decode(logits, lengths, vocab))
            expected.extend(batch["labels"]); paths.extend(batch["paths"])
    metrics = summarize_pairs(expected, predicted)
    metrics["loss"] = total_loss / len(dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "expected", "predicted", "exact"])
        writer.writeheader()
        writer.writerows({"path": p, "expected": e, "predicted": q, "exact": e == q}
                         for p, e, q in zip(paths, expected, predicted))
    args.output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
