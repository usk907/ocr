#!/usr/bin/env python3
"""Optional launcher for official PaddleOCR training with a license-gated checkpoint.

This wrapper does not download code or model weights. Supply a pinned PaddleOCR
checkout, a matching training YAML, and an explicitly verified checkpoint sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paddleocr-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Compatible PaddleOCR .pdparams checkpoint (not an ONNX export)")
    parser.add_argument("--license-record", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Actually start training; default is dry-run")
    args = parser.parse_args()
    train_entry = args.paddleocr_root / "tools" / "train.py"
    for required in (train_entry, args.config, args.checkpoint, args.license_record):
        if not required.is_file():
            raise FileNotFoundError(required)
    record = json.loads(args.license_record.read_text(encoding="utf-8"))
    if record.get("license") != "Apache-2.0" or record.get("license_verified") is not True:
        raise ValueError("Only a manually verified Apache-2.0 model checkpoint is allowed here")
    if record.get("sha256", "").lower() != sha256(args.checkpoint):
        raise ValueError("Checkpoint hash does not match its license record")
    if "PP-OCRv6" not in record.get("model", "") or not record.get("source"):
        raise ValueError("License record must identify the official PP-OCRv6 checkpoint source")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pretrained_prefix = str(args.checkpoint.with_suffix(""))
    command = [sys.executable, str(train_entry), "-c", str(args.config), "-o",
               f"Global.pretrained_model={pretrained_prefix}",
               f"Global.save_model_dir={args.output_dir}"]
    print(json.dumps({"command": command, "checkpoint_sha256": record["sha256"],
                      "license": record["license"], "execute": args.execute}, indent=2))
    if args.execute:
        subprocess.run(command, cwd=args.paddleocr_root, check=True)


if __name__ == "__main__":
    main()
