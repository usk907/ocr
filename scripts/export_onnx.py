#!/usr/bin/env python3
"""Export an OdoOCR checkpoint with dynamic batch and width axes for CPU inference."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from odocr.model import OdometerCRNN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vocab = checkpoint.get("vocab", checkpoint.get("config", {}).get("vocab", "0123456789."))
    model = OdometerCRNN(vocab).eval()
    model.load_state_dict(checkpoint["model"])
    dummy = torch.ones(1, 1, 32, 160, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(args.output), input_names=["images"], output_names=["log_probs"],
        opset_version=17,
        dynamic_axes={"images": {0: "batch", 3: "width"},
                      "log_probs": {0: "time", 1: "batch"}},
        dynamo=False,
    )
    args.output.with_suffix(".vocab.txt").write_text(vocab + "\n", encoding="utf-8")
    print(f"exported {args.output}; vocab={vocab!r}")


if __name__ == "__main__":
    main()
