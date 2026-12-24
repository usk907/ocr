"""Train and export a lightweight single-class YOLO odometer display detector (v2).

Saves outputs strictly under runs/odo_detector_v2/ — NEVER overwrites
production runs/odo_detector/weights/best.onnx.

License note:
  Ultralytics YOLO11 / YOLOv8 weights and code default to AGPL-3.0.
  Confirm AGPL compliance or an Enterprise License before commercial closed-source deployment.

Requires:
  - CUDA PyTorch for RTX 3050 (or Google Colab GPU)
  - Local or downloadable pretrained checkpoint (e.g. yolo11n.pt)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "training" / "detector_dataset_v2" / "data.yaml"
DEFAULT_EXT_DATA = ROOT / "training" / "detector_dataset_v2" / "data_ext_eval.yaml"
DEFAULT_OUT = ROOT / "runs" / "odo_detector_v2"


def verify_dataset_integrity(data_yaml: Path) -> None:
    ds_root = data_yaml.parent
    manifest_p = ds_root / "export_manifest.csv"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_p}")
    rows = list(csv.DictReader(manifest_p.open("r", encoding="utf-8")))
    seen_sha = {}
    for r in rows:
        sp, sha = r["split"], r["sha256"]
        if sha in seen_sha and seen_sha[sha] != sp:
            raise ValueError(f"Cross-split SHA-256 leak: {sha} in {seen_sha[sha]} and {sp}")
        seen_sha[sha] = sp
    print(f"Dataset integrity OK: {len(rows)} unique images, 0 cross-split SHA leaks.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train YOLO odometer display detector v2")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--ext-data", type=Path, default=DEFAULT_EXT_DATA)
    ap.add_argument("--model", default="yolo11n.pt", help="Pretrained lightweight checkpoint")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=960, help="Higher imgsz improves tiny LCD boxes (area ~0.2-0.5%)")
    ap.add_argument("--batch", type=int, default=8, help="Use 8 for RTX 3050 4GB at 960px or 16 at 640px")
    ap.add_argument("--device", default="0", help="CUDA device id ('0') or 'cpu'")
    ap.add_argument("--project", type=Path, default=ROOT / "runs")
    ap.add_argument("--name", default="odo_detector_v2")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    verify_dataset_integrity(args.data)

    import torch
    from ultralytics import YOLO

    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA not available in current Python environment "
            f"(torch={torch.__version__}). Install CUDA PyTorch for RTX 3050 or run on Colab GPU:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124\n"
            "Or pass --device cpu for slow CPU test runs."
        )

    out_dir = (args.project / args.name).resolve()
    prod_onnx = (ROOT / "runs" / "odo_detector" / "weights" / "best.onnx").resolve()
    if (out_dir / "weights" / "best.onnx").resolve() == prod_onnx:
        raise ValueError("Refusing to overwrite production runs/odo_detector/weights/best.onnx")

    model = YOLO(args.model)
    # Tailored augmentations for tilted/small/glared dashboard odometer displays.
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        seed=args.seed,
        save_period=10,
        # Rotation/perspective/photometric augmentations matching real field captures.
        degrees=35.0,
        perspective=0.0008,
        scale=0.5,
        translate=0.15,
        fliplr=0.0,  # Never mirror digits!
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        mosaic=0.8,
        close_mosaic=15,
        cos_lr=True,
        workers=2,
    )

    best_pt = out_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected trained weights missing: {best_pt}")

    best_model = YOLO(str(best_pt))
    metrics_report = {}
    for label, yaml_p, split in (
        ("internal_val", args.data, "val"),
        ("internal_test", args.data, "test"),
        ("external_val", args.ext_data, "val"),
    ):
        if Path(yaml_p).is_file():
            m = best_model.val(data=str(yaml_p), split=split, imgsz=args.imgsz, device=args.device, plots=False)
            metrics_report[label] = {
                "precision": round(float(m.box.mp), 4),
                "recall": round(float(m.box.mr), 4),
                "mAP50": round(float(m.box.map50), 4),
                "mAP50_95": round(float(m.box.map), 4),
            }

    onnx_path = best_model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=18, dynamic=False)
    report = {
        "best_pt": str(best_pt),
        "onnx_path": str(onnx_path),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "metrics": metrics_report,
        "license_note": "Ultralytics AGPL-3.0 by default; verify compliance/Enterprise License before commercial use.",
    }
    (out_dir / "training_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
