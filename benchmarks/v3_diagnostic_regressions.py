"""Supplemental old/new V3 comparison for named diagnostic images only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from analysis.v3_experimental import ExperimentalConfig, ExperimentalV3Pipeline

NAMES = ("od19.jpg", "od51.jpg", "od32.jpg", "od92.jpg", "ODO V 17.jpg")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old-results", type=Path, default=ROOT / "benchmarks/v3_full_only_20261224/results.json")
    p.add_argument("--input", type=Path, default=ROOT / "dataset/train/train")
    p.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks/v3_experimental_60_20261224")
    p.add_argument("--detector", type=Path, default=ROOT / "models/odometer_round3_best.pt")
    p.add_argument("--digit-model", type=Path, default=ROOT / "models/weights.pt")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    old_rows = json.loads(args.old_results.read_text(encoding="utf-8"))
    old = {Path(r["relative_path"]).name: r["v3"] for r in old_rows}
    input_files = {p.name: p for p in args.input.rglob("*") if p.is_file()}
    cases = [name for name in NAMES if name in old and name in input_files]
    if not cases:
        raise SystemExit("None of the named diagnostic cases were found in both saved results and input directory")
    from rapidocr import RapidOCR
    engine = RapidOCR()
    pipeline = ExperimentalV3Pipeline.load(ExperimentalConfig(args.detector.resolve(), args.digit_model.resolve(),
        device=args.device, max_regions=5), recognizer=engine.recognize_txt)
    results = []
    for name in cases:
        image = cv2.imread(str(input_files[name]), cv2.IMREAD_COLOR)
        started = time.perf_counter()
        new = pipeline.analyze(image) if image is not None else {"status": "SOURCE_UNREADABLE", "selected_candidate": None,
            "review_required": True, "diagnostic_failure_categories": ["SOURCE_UNREADABLE"]}
        new["processing_time_ms"] = round((time.perf_counter() - started) * 1000, 2)
        prior = old[name]
        results.append({"image": name, "old_v3": prior, "experimental_v3": new,
            "prediction_changed": prior.get("selected_candidate") != new.get("selected_candidate"),
            "status_changed": prior.get("status") != new.get("status"),
            "review_flag_changed": bool(prior.get("review_required", True)) != bool(new.get("review_required", True)),
            "selected_box_changed": prior.get("selected_bbox") != new.get("selected_bbox"),
            "old_crop_bounds": prior.get("crop_bounds"), "new_crop_bounds": new.get("crop_bounds"),
            "old_prediction": prior.get("selected_candidate"), "new_prediction": new.get("selected_candidate"),
            "old_status": prior.get("status"), "new_status": new.get("status"),
            "old_angle": prior.get("selected_angle"), "new_angle": new.get("selected_angle"),
            "old_digit_model_reading": prior.get("digit_model_reading"),
            "new_digit_model_reading": new.get("digit_model_reading"),
            "new_regions_evaluated": new.get("regions_evaluated", 0),
            "new_failure_categories": new.get("diagnostic_failure_categories", []),
            "new_uncertainty_reasons": new.get("uncertainty_reasons", []),
            "new_runtime_ms": new["processing_time_ms"]})
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostic_cases.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = ["image", "old_prediction", "new_prediction", "prediction_changed", "old_status", "new_status",
              "status_changed", "review_flag_changed", "old_angle", "new_angle", "old_crop_bounds", "new_crop_bounds",
              "new_regions_evaluated", "old_digit_model_reading", "new_digit_model_reading", "new_failure_categories", "new_runtime_ms"]
    with (out / "diagnostic_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in results: w.writerow({k: json.dumps(r[k]) if isinstance(r[k], list) else r[k] for k in fields})
    for r in results:
        print(f"{r['image']}: {r['old_prediction']} ({r['old_status']}, angle {r['old_angle']}) -> "
              f"{r['new_prediction']} ({r['new_status']}, angle {r['new_angle']}); "
              f"box_changed={r['selected_box_changed']}; regions={r['new_regions_evaluated']}; "
              f"review {r['review_flag_changed']}")


if __name__ == "__main__":
    main()
