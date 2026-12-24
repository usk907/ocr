"""Compare experimental V3 with saved V3 on the exact reviewer manifest."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.v3_experimental import ExperimentalConfig, ExperimentalV3Pipeline


def summary(rows, key):
    readings = [r[key].get("selected_candidate") for r in rows]
    times = [r[key].get("processing_time_ms") for r in rows if r[key].get("processing_time_ms") is not None]
    n = len(rows)
    return {"images": n, "reading_coverage_count": sum(x is not None for x in readings),
            "reading_coverage": sum(x is not None for x in readings) / n if n else None,
            "review_count": sum(bool(r[key].get("review_required", True)) for r in rows),
            "review_rate": sum(bool(r[key].get("review_required", True)) for r in rows) / n if n else None,
            "statuses": dict(sorted(__import__("collections").Counter(r[key].get("status") for r in rows).items())),
            "mean_processing_time_ms": statistics.mean(times) if times else None,
            "p95_processing_time_ms": float(np.percentile(times, 95)) if times else None}


def serial(row, old):
    start = time.perf_counter()
    image = cv2.imread(str(row["original_path"]), cv2.IMREAD_COLOR)
    if image is None:
        return {"status": "SOURCE_UNREADABLE", "selected_candidate": None,
                "review_required": True, "processing_time_ms": round((time.perf_counter()-start)*1000, 2),
                "diagnostic_failure_categories": ["SOURCE_UNREADABLE"], "error": "cv2.imread returned None"}
    result = pipeline.analyze(image)
    result["processing_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks/v3_review_60_20261224/sample_manifest.json")
    parser.add_argument("--old-results", type=Path, default=ROOT / "benchmarks/v3_full_only_20261224/results.json")
    parser.add_argument("--labels", type=Path, default=ROOT / "benchmarks/v3_review_60_20261224/human_labels.json")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/v3_experimental_60_20261224")
    parser.add_argument("--detector", type=Path, default=ROOT / "models/odometer_round3_best.pt")
    parser.add_argument("--digit-model", type=Path, default=ROOT / "models/weights.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-regions", type=int, default=5)
    parser.add_argument("--min-complete-digits", type=int, default=3)
    parser.add_argument("--max-mileage-digits", type=int, default=10)
    parser.add_argument("--finalize-existing", action="store_true",
                        help="Build summary from comparison/results.json without loading models or rerunning inference")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.finalize_existing:
        if not out.is_dir() or not (out / "results.json").is_file():
            raise SystemExit(f"Cannot finalize; no saved results.json under {out}")
        rows = json.loads((out / "results.json").read_text(encoding="utf-8"))
        if len(rows) != 60:
            raise SystemExit(f"Expected 60 saved comparison rows, found {len(rows)}")
    else:
        out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    old_raw = json.loads(args.old_results.read_text(encoding="utf-8"))
    old = {r["relative_path"]: r["v3"] for r in old_raw}
    items = manifest["items"]
    missing_old = [item["relative_path"] for item in items if item["relative_path"] not in old]
    if missing_old:
        raise SystemExit(f"Manifest paths absent from saved V3 results: {missing_old[:5]}")
    if len(items) != 60 or len({x["relative_path"] for x in items}) != 60:
        raise SystemExit("Expected exactly 60 unique manifest items")
    config = ExperimentalConfig(args.detector.resolve(), args.digit_model.resolve(), device=args.device,
        max_regions=max(1, args.max_regions), min_complete_digits=args.min_complete_digits,
        max_mileage_digits=args.max_mileage_digits)
    pipeline = None
    if not args.finalize_existing:
        from rapidocr import RapidOCR
        engine = RapidOCR()
        pipeline = ExperimentalV3Pipeline.load(config, recognizer=engine.recognize_txt)
        rows = []
        for i, item in enumerate(items, 1):
            started = time.perf_counter()
            image = cv2.imread(item["original_path"], cv2.IMREAD_COLOR)
            if image is None:
                new = {"status": "SOURCE_UNREADABLE", "selected_candidate": None,
                       "review_required": True, "diagnostic_failure_categories": ["SOURCE_UNREADABLE"],
                       "uncertainty_reasons": ["cv2_imread_failed"]}
            else:
                new = pipeline.analyze(image)
            new["processing_time_ms"] = round((time.perf_counter() - started) * 1000, 2)
            prior = old[item["relative_path"]]
            rows.append({"relative_path": item["relative_path"], "manifest_status": item["status"],
                "old_v3": prior, "experimental_v3": new,
                "comparison": {"prediction_changed": prior.get("selected_candidate") != new.get("selected_candidate"),
                    "status_changed": prior.get("status") != new.get("status"),
                    "review_flag_changed": bool(prior.get("review_required", True)) != bool(new.get("review_required", True)),
                    "detection_count_changed": prior.get("detection_count", 0) != new.get("detection_count", 0),
                    "selected_box_changed": prior.get("selected_bbox") != new.get("selected_bbox"),
                    "crop_bounds_changed": prior.get("crop_bounds") != new.get("crop_bounds"),
                    "old_region_count": prior.get("detection_count", 0), "new_regions_evaluated": new.get("regions_evaluated", 0),
                    "old_digit_disagrees": bool(prior.get("digit_model_reading") and prior.get("digit_model_reading") != prior.get("selected_candidate")),
                    "new_digit_disagrees": bool(new.get("digit_model_reading") and new.get("digit_model_reading") != new.get("selected_candidate")),
                    "runtime_delta_ms": round(new["processing_time_ms"] - float(prior.get("processing_time_ms") or 0), 2)}})
            if i % 10 == 0 or i == len(items):
                print(f"Processed {i}/{len(items)}")

    (out / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = ["relative_path", "manifest_status", "old_prediction", "new_prediction", "prediction_changed",
        "old_status", "new_status", "old_review_required", "new_review_required", "review_flag_changed",
        "old_bbox", "new_bbox", "old_crop_bounds", "new_crop_bounds", "old_detection_count",
        "new_detection_count", "new_regions_evaluated", "old_angle", "new_angle", "old_digit_reading",
        "new_digit_reading", "old_digit_disagrees", "new_digit_disagrees", "old_runtime_ms",
        "new_runtime_ms", "runtime_delta_ms", "failure_categories"]
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in rows:
            a, b, c = r["old_v3"], r["experimental_v3"], r["comparison"]
            writer.writerow({"relative_path": r["relative_path"], "manifest_status": r["manifest_status"],
                "old_prediction": a.get("selected_candidate"), "new_prediction": b.get("selected_candidate"),
                "prediction_changed": c["prediction_changed"], "old_status": a.get("status"), "new_status": b.get("status"),
                "old_review_required": a.get("review_required"), "new_review_required": b.get("review_required"),
                "review_flag_changed": c["review_flag_changed"], "old_bbox": json.dumps(a.get("selected_bbox")),
                "new_bbox": json.dumps(b.get("selected_bbox")), "old_crop_bounds": json.dumps(a.get("crop_bounds")),
                "new_crop_bounds": json.dumps(b.get("crop_bounds")), "old_detection_count": a.get("detection_count"),
                "new_detection_count": b.get("detection_count"), "new_regions_evaluated": b.get("regions_evaluated", 0),
                "old_angle": a.get("selected_angle"), "new_angle": b.get("selected_angle"),
                "old_digit_reading": a.get("digit_model_reading"), "new_digit_reading": b.get("digit_model_reading"),
                "old_digit_disagrees": c["old_digit_disagrees"], "new_digit_disagrees": c["new_digit_disagrees"],
                "old_runtime_ms": a.get("processing_time_ms"), "new_runtime_ms": b.get("processing_time_ms"),
                "runtime_delta_ms": c["runtime_delta_ms"],
                "failure_categories": ";".join(b.get("diagnostic_failure_categories", []))})
    labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels.is_file() else []
    approved = [x for x in labels if x.get("decision") == "APPROVED"]
    comparison_counts = {key: sum(r["comparison"][key] for r in rows) for key in
        ("prediction_changed", "status_changed", "review_flag_changed", "detection_count_changed",
         "selected_box_changed", "crop_bounds_changed", "old_digit_disagrees", "new_digit_disagrees")}
    summary_doc = {"manifest": str(args.manifest.resolve()), "image_count": len(rows),
        "models": {"detector": str(config.detector_path), "digit_model": str(config.digit_model_path), "device": pipeline.device if pipeline else args.device},
        "experimental_config": {"max_regions": config.max_regions,
            "min_complete_digits": config.min_complete_digits, "max_mileage_digits": config.max_mileage_digits,
            "ocr_confidence": config.ocr_confidence, "crop_padding": config.crop_padding,
            "small_crop_no_reading_area_fraction": config.small_crop_no_reading_area_fraction,
            "region_confidence_weight": config.region_confidence_weight},
        "old_v3": summary(rows, "old_v3"), "experimental_v3": summary(rows, "experimental_v3"),
        "comparison_counts": comparison_counts,
        "mean_runtime_delta_ms": statistics.mean(r["comparison"]["runtime_delta_ms"] for r in rows),
        "old_boxes_evaluated": sum(r["old_v3"].get("detection_count", 0) for r in rows),
        "experimental_boxes_evaluated": sum(r["experimental_v3"].get("regions_evaluated", 0) for r in rows),
        "experimental_failure_category_counts": dict(__import__("collections").Counter(
            c for r in rows for c in r["experimental_v3"].get("diagnostic_failure_categories", []))),
        "approved_human_reading_count": len(approved),
        "accuracy_metrics": None if not approved else {"note": "Accuracy metrics are intentionally omitted by this comparison runner; use the separate reviewer evaluation after human approval."},
        "ground_truth_note": "No unapproved model output was used as a label. With zero approved human readings, only coverage, status, runtime and prediction/crop changes are reported.",
        "diagnostic_examples": {name: next(r for r in rows if Path(r["relative_path"]).name == name) for name in
            ("od19.jpg", "od51.jpg", "od32.jpg", "od92.jpg", "ODO V 17.jpg")
            if any(Path(r["relative_path"]).name == name for r in rows)}}
    (out / "summary.json").write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"old_v3": summary_doc["old_v3"], "experimental_v3": summary_doc["experimental_v3"],
                      "comparison_counts": comparison_counts, "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
