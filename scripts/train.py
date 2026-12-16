#!/usr/bin/env python3
"""Train/resume the isolated OdoOCR CRNN; does not touch production OCR."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
from functools import partial
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from odocr.data import OdometerDataset, collate_batch, read_manifest
from odocr.metrics import summarize_pairs
from odocr.model import OdometerCRNN, greedy_decode


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_license(sidecar: Path, checkpoint: Path) -> dict:
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    allowed = {"Apache-2.0", "MIT", "BSD-3-Clause"}
    if record.get("license") not in allowed or record.get("license_verified") is not True:
        raise ValueError("Checkpoint sidecar must declare a verified permissive license")
    if record.get("sha256", "").lower() != sha256(checkpoint):
        raise ValueError("Checkpoint SHA-256 does not match the license/provenance sidecar")
    if not record.get("source") or not record.get("copyright_notice"):
        raise ValueError("Checkpoint sidecar needs source and copyright_notice")
    return record


def evaluate(model, loader, criterion, device, vocab, amp_enabled):
    model.eval()
    total_loss = 0.0
    expected, predicted = [], []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            widths = batch["widths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            context = torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled) if device.type == "cuda" else nullcontext()
            with context:
                log_probs = model(images)
                input_lengths = model.output_lengths(widths).to(device)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
            total_loss += float(loss.item()) * len(batch["labels"])
            predicted.extend(greedy_decode(log_probs, input_lengths, vocab))
            expected.extend(batch["labels"])
    metrics = summarize_pairs(expected, predicted)
    metrics["loss"] = total_loss / max(1, len(loader.dataset))
    return metrics


def save_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-license", type=Path, default=None)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and cfg.get("amp", "auto") != "off"
    print(f"device={device} cuda_name={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'n/a'} amp={amp_enabled}")

    vocab = cfg.get("vocab", "0123456789.")
    train_ds = OdometerDataset(args.train, args.image_root, cfg["image_height"], cfg["max_width"], vocab)
    val_ds = OdometerDataset(args.validation, args.image_root, cfg["image_height"], cfg["max_width"], vocab)
    collate = partial(collate_batch, vocab=vocab)
    workers = int(cfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True,
                              num_workers=workers, collate_fn=collate, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False,
                            num_workers=workers, collate_fn=collate, pin_memory=device.type == "cuda")

    model = OdometerCRNN(vocab).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]),
                                  weight_decay=float(cfg.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)
    criterion = nn.CTCLoss(blank=model.blank_index, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch, best_loss, stale = 0, float("inf"), 0
    history_path = args.output_dir / "metrics.jsonl"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        # Resume only trusted checkpoints created by this training utility.
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if state.get("format") != "odoocr-crnn-v1":
            raise ValueError("Unsupported checkpoint format")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]); best_loss = float(state["best_val_loss"])
        stale = int(state.get("stale_epochs", 0))
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"resumed at epoch={start_epoch}")
    elif args.init_checkpoint:
        if not args.checkpoint_license:
            raise ValueError("Fine-tuning an external checkpoint requires --checkpoint-license JSON")
        license_record = verify_license(args.checkpoint_license, args.init_checkpoint)
        state = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        weights = state.get("model", state.get("state_dict", state))
        model.load_state_dict(weights, strict=True)
        print(f"initialized from verified {license_record['license']} checkpoint: {args.init_checkpoint}")

    for epoch in range(start_epoch, int(cfg["epochs"])):
        model.train(); optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for step, batch in enumerate(train_loader):
            images = batch["images"].to(device, non_blocking=True)
            widths = batch["widths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)
            context = torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled) if device.type == "cuda" else nullcontext()
            with context:
                log_probs = model(images)
                input_lengths = model.output_lengths(widths).to(device)
                loss = criterion(log_probs.float(), targets, input_lengths, target_lengths)
                scaled_loss = loss / int(cfg["grad_accum_steps"])
            scaler.scale(scaled_loss).backward()
            if (step + 1) % int(cfg["grad_accum_steps"]) == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            running += float(loss.item()) * len(batch["labels"])

        train_loss = running / max(1, len(train_ds))
        val = evaluate(model, val_loader, criterion, device, vocab, amp_enabled)
        scheduler.step(float(val["loss"]))
        row = {"epoch": epoch + 1, "train_loss": train_loss, **{f"validation_{k}": v for k, v in val.items()},
               "learning_rate": optimizer.param_groups[0]["lr"], "device": str(device), "amp": amp_enabled}
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, sort_keys=True))
        if float(val["loss"]) < best_loss:
            best_loss, stale = float(val["loss"]), 0
            save_atomic({"format": "odoocr-crnn-v1", "model": model.state_dict(),
                         "vocab": vocab, "config": cfg, "epoch": epoch + 1,
                         "validation": val}, args.output_dir / "best.pt")
        else:
            stale += 1
        checkpoint = {
            "format": "odoocr-crnn-v1", "epoch": epoch + 1, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_val_loss": best_loss, "stale_epochs": stale,
            "config": cfg, "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }
        save_atomic(checkpoint, args.output_dir / "last.pt")
        if stale >= int(cfg.get("early_stopping_patience", 10)):
            print("early stopping: validation loss did not improve")
            break


if __name__ == "__main__":
    main()
