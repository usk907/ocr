"""Run experimental V3 and compare it with the existing legacy and V2 paths.

Default input is intentionally fixed to dataset/train/train as requested.
Outputs are versioned: an existing output directory is never overwritten.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.v3_pipeline import V3Config, V3Pipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parse_class_ids(raw):
    if not raw:
        return None
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def get_odo(result):
    data = result.get("extractedData") or result.get("parameters") or {}
    item = data.get("odometer") or {}
    if not isinstance(item, dict):
        return None, False
    return item.get("digits", item.get("value")), bool(item.get("requiresReview", result.get("redoRequired", True)))


def image_key(path: Path, source: Path) -> str:
    relative = path.relative_to(source).as_posix()
    readable = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in relative)
    return readable[:100] + "_" + hashlib.sha1(relative.encode("utf-8")).hexdigest()[:8]


def run_legacy(service, data, name):
    started = time.perf_counter()
    result = service._process_legacy(data, {"image": name}, "odometer", started,
                                     time.monotonic() + service.OCR_REQUEST_TIMEOUT_SEC)
    return {"result": result, "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)}


def run_v2(service, data, name):
    started = time.perf_counter()
    image = service.decode_and_resize(data, max_width=4096)
    internal = service.registry.get("dashboard").analyze(image)
    internal["image"] = name
    return {"result": service.format_response(internal),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)}


def write_image(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def draw_overlay(image, detections, selected_bbox=None):
    out = image.copy()
    for item in detections or []:
        x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
        chosen = selected_bbox is not None and item["bbox"] == selected_bbox
        color = (20, 220, 20) if chosen else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{item.get('class_name')} {item.get('confidence', 0):.2f}"
        cv2.putText(out, label, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return out


def save_contact_sheets(items, output: Path, group_name: str, columns=4, rows=4):
    if not items:
        return []
    sheet_dir = output / "contact_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    page_size = columns * rows
    paths = []
    font = ImageFont.load_default()
    for page, start in enumerate(range(0, len(items), page_size), 1):
        subset = items[start:start + page_size]
        cell_w, cell_h = 300, 230
        sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
        draw = ImageDraw.Draw(sheet)
        for index, item in enumerate(subset):
            row, col = divmod(index, columns)
            x, y = col * cell_w, row * cell_h
            path = output / item["overlay_path"]
            try:
                image = Image.open(path).convert("RGB")
                image.thumbnail((cell_w - 12, cell_h - 40))
                sheet.paste(image, (x + (cell_w - image.width) // 2, y + 4))
            except Exception:
                draw.rectangle((x + 5, y + 5, x + cell_w - 5, y + cell_h - 40), outline="red")
            label = f"{item['image']} | {item['v3_status']} | {item.get('selected_candidate') or '-'}"
            draw.text((x + 6, y + cell_h - 32), label[:48], fill="black", font=font)
        safe_group = "".join(c if c.isalnum() or c in "-_" else "_" for c in group_name)
        path = sheet_dir / f"{safe_group}_page_{page:03d}.jpg"
        sheet.save(path, quality=88)
        paths.append(path.relative_to(output).as_posix())
    return paths


def load_truth(path: Path | None):
    if path is None or not path.is_file():
        return None
    truth = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            image = (row.get("image") or row.get("filename") or "").strip()
            value = (row.get("odometer") or row.get("reading") or "").strip()
            if image and value:
                truth[Path(image).name] = value
    return truth


def exact_metrics(records, truth):
    if not truth:
        return {name: {"verified_count": 0, "exact_match_accuracy": None,
                       "note": "No verified ground-truth CSV was provided or found."}
                for name in ("legacy", "v2", "v3")}
    metrics = {}
    for name in ("legacy", "v2", "v3"):
        eligible = [(r, truth[r["image"]]) for r in records if r["image"] in truth]
        correct = 0
        for row, expected in eligible:
            if name == "v3":
                actual = row.get("v3", {}).get("selected_candidate")
            else:
                actual, _ = get_odo((row.get(name) or {}).get("result") or {})
            if actual is not None and str(actual).strip() == expected:
                correct += 1
        metrics[name] = {"verified_count": len(eligible), "correct_count": correct,
                         "exact_match_accuracy": correct / len(eligible) if eligible else None}
    return metrics


def pipeline_summary(records, name):
    if name != "v3" and not any(name in row for row in records):
        return {"images": len(records), "not_run": True,
                "note": "This pipeline was disabled for this run."}
    if name == "v3":
        get_value = lambda r: r.get("v3", {}).get("selected_candidate")
        get_review = lambda r: bool(r.get("v3", {}).get("review_required", True))
        get_status = lambda r: r.get("v3", {}).get("status", "ERROR")
        get_time = lambda r: (r.get("v3", {}).get("processing_time_ms"))
    else:
        get_value = lambda r: get_odo((r.get(name) or {}).get("result") or {})[0]
        get_review = lambda r: get_odo((r.get(name) or {}).get("result") or {})[1]
        get_status = lambda r: str(((r.get(name) or {}).get("result") or {}).get("status", "ERROR")).upper()
        get_time = lambda r: (r.get(name) or {}).get("elapsed_ms")
    values = [get_value(r) for r in records]
    times = [float(v) for r in records if (v := get_time(r)) is not None]
    n = len(records)
    return {"images": n, "reading_coverage_count": sum(v is not None for v in values),
            "reading_coverage": sum(v is not None for v in values) / n if n else None,
            "review_count": sum(get_review(r) for r in records),
            "review_rate": sum(get_review(r) for r in records) / n if n else None,
            "statuses": {key: sum(get_status(r) == key for r in records)
                         for key in sorted({get_status(r) for r in records})},
            "mean_processing_time_ms": statistics.mean(times) if times else None,
            "p95_processing_time_ms": float(np.percentile(times, 95)) if times else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(ROOT / "dataset" / "train" / "train"))
    parser.add_argument("--detector", default=str(ROOT / "models" / "odometer_round3_best.pt"))
    parser.add_argument("--digit-model", default=str(ROOT / "models" / "weights.pt"))
    parser.add_argument("--output", default=str(ROOT / "benchmarks" / ("v3_" + datetime.now().strftime("%Y%m%dT%H%M%S"))))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--det-conf", type=float, default=0.15)
    parser.add_argument("--digit-conf", type=float, default=0.25)
    parser.add_argument("--ocr-conf", type=float, default=0.70)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--crop-padding", type=float, default=0.08)
    parser.add_argument("--display-class-ids", default=None, help="Comma-separated detector class IDs when metadata is ambiguous")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ground-truth", default=None, help="Verified CSV with image,odometer columns")
    parser.add_argument("--no-legacy", action="store_true")
    parser.add_argument("--no-v2", action="store_true")
    args = parser.parse_args()

    source, output = Path(args.input).resolve(), Path(args.output).resolve()
    if not source.is_dir():
        raise SystemExit(f"Input directory does not exist: {source}")
    images = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit is not None:
        images = images[:max(0, args.limit)]
    if not images:
        raise SystemExit(f"No supported images found under {source}")
    if output.exists():
        raise SystemExit(f"Output already exists; choose a new versioned path: {output}")
    output.mkdir(parents=True)

    config = V3Config(Path(args.detector).resolve(), Path(args.digit_model).resolve(),
                      args.det_conf, args.digit_conf, args.imgsz, args.crop_padding,
                      args.ocr_conf, args.device, parse_class_ids(args.display_class_ids))
    try:
        v3 = V3Pipeline.load(config)
    except Exception as exc:
        (output / "startup_error.json").write_text(json.dumps({"error": str(exc)}, indent=2), encoding="utf-8")
        raise SystemExit(f"V3 model startup failed: {exc}")

    service = None
    if not args.no_legacy or not args.no_v2:
        import main as service
    records = []
    failures = []
    overlay_items = []
    started_all = time.perf_counter()
    for index, path in enumerate(images, 1):
        key = image_key(path, source)
        row = {"image": path.name, "relative_path": path.relative_to(source).as_posix()}
        data = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            row["v3"] = {"status": "INVALID_CROP", "selected_candidate": None,
                         "review_required": True, "uncertainty_reasons": ["opencv_decode_failed"]}
            failures.append({"image": path.name, "pipeline": "image_decode", "error": "opencv_decode_failed"})
            overlay_rel = f"overlays/{key}.jpg"
            write_image(output / overlay_rel, np.zeros((320, 480, 3), dtype=np.uint8))
            row["overlay_path"] = overlay_rel
            overlay_items.append({"image": path.name, "overlay_path": overlay_rel,
                "v3_status": "INVALID_CROP", "selected_candidate": None})
            records.append(row)
            continue
        v3_start = time.perf_counter()
        try:
            result = v3.analyze(image)
            result["processing_time_ms"] = round((time.perf_counter() - v3_start) * 1000, 2)
            row["v3"] = result
            overlay = draw_overlay(image, result.get("detections", []), result.get("selected_bbox"))
            cv2.putText(overlay, f"{result.get('status')} | {result.get('selected_candidate') or '-'}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            overlay_rel = f"overlays/{key}.jpg"
            write_image(output / overlay_rel, overlay)
            row["overlay_path"] = overlay_rel
            if result.get("crop_bounds"):
                row["overlay_path"] = overlay_rel
                x1, y1, x2, y2 = result.get("crop_bounds", [0, 0, 0, 0])
                crop = image[y1:y2, x1:x2]
                if crop.size:
                    write_image(output / "crops" / f"{key}.jpg", crop)
                if result.get("review_required"):
                    for candidate in result.get("rotation_candidates", []):
                        angle = candidate["angle"]
                        view = crop if angle == 0 else cv2.rotate(crop, {90: cv2.ROTATE_90_CLOCKWISE,
                            180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[angle])
                        write_image(output / "review_rotations" / f"{key}_{angle}.jpg", view)
            overlay_items.append({"image": path.name, "overlay_path": overlay_rel,
                "v3_status": result.get("status"), "selected_candidate": result.get("selected_candidate")})
        except Exception as exc:
            row["v3"] = {"status": "ERROR", "selected_candidate": None,
                         "review_required": True, "uncertainty_reasons": [type(exc).__name__, str(exc)]}
            failures.append({"image": path.name, "pipeline": "v3", "error": repr(exc)})
            overlay_rel = f"overlays/{key}.jpg"
            write_image(output / overlay_rel, image)
            row["overlay_path"] = overlay_rel
            overlay_items.append({"image": path.name, "overlay_path": overlay_rel,
                "v3_status": "ERROR", "selected_candidate": None})
        if service is not None and not args.no_legacy:
            try:
                row["legacy"] = run_legacy(service, data, path.name)
            except Exception as exc:
                failures.append({"image": path.name, "pipeline": "legacy", "error": repr(exc)})
                row["legacy"] = {"error": repr(exc)}
        if service is not None and not args.no_v2:
            try:
                row["v2"] = run_v2(service, data, path.name)
            except Exception as exc:
                failures.append({"image": path.name, "pipeline": "v2", "error": repr(exc)})
                row["v2"] = {"error": repr(exc)}
        records.append(json_safe(row))
        if index % 25 == 0 or index == len(images):
            (output / "progress.json").write_text(json.dumps({"processed": index,
                "total": len(images), "elapsed_seconds": round(time.perf_counter() - started_all, 2)}, indent=2), encoding="utf-8")
        print(f"{index}/{len(images)} {path.name} {row.get('v3', {}).get('status', 'ERROR')}", flush=True)

    fields = ["image", "relative_path", "v3_status", "selected_candidate", "selected_angle", "ocr_confidence",
              "digit_model_reading", "digit_agreement", "review_required", "uncertainty_reasons", "detection_count",
              "detector_confidence", "selected_bbox", "legacy_reading", "legacy_status", "legacy_review", "legacy_ms",
              "v2_reading", "v2_status", "v2_review", "v2_ms", "v3_ms", "error"]
    with (output / "results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            v3r, legacy, v2 = row.get("v3", {}), row.get("legacy", {}), row.get("v2", {})
            lr, vr = legacy.get("result", {}), v2.get("result", {})
            lv, lreview = get_odo(lr) if lr else (None, True)
            vv, vreview = get_odo(vr) if vr else (None, True)
            writer.writerow({"image": row["image"], "relative_path": row["relative_path"],
                "v3_status": v3r.get("status"), "selected_candidate": v3r.get("selected_candidate"),
                "selected_angle": v3r.get("selected_angle"), "ocr_confidence": v3r.get("ocr_confidence"),
                "digit_model_reading": v3r.get("digit_model_reading"), "digit_agreement": v3r.get("digit_agreement"),
                "review_required": v3r.get("review_required"), "uncertainty_reasons": ";".join(v3r.get("uncertainty_reasons", [])),
                "detection_count": v3r.get("detection_count"), "detector_confidence": v3r.get("detector_confidence"),
                "selected_bbox": json.dumps(v3r.get("selected_bbox")), "legacy_reading": lv,
                "legacy_status": (lr or {}).get("status"), "legacy_review": lreview, "legacy_ms": legacy.get("elapsed_ms"),
                "v2_reading": vv, "v2_status": (vr or {}).get("status"), "v2_review": vreview,
                "v2_ms": v2.get("elapsed_ms"), "v3_ms": v3r.get("processing_time_ms"),
                "error": row.get("error")})

    (output / "results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    statuses = sorted({item["v3_status"] for item in overlay_items})
    sheets = {"all": save_contact_sheets(overlay_items, output, "all")}
    for status in statuses:
        sheets[status] = save_contact_sheets([x for x in overlay_items if x["v3_status"] == status], output, status)
    truth_path = Path(args.ground_truth).resolve() if args.ground_truth else None
    truth = load_truth(truth_path)
    summary = {"input_directory": str(source), "supported_image_count": len(images),
        "extensions": sorted(IMAGE_EXTS), "models": {"detector": str(config.detector_path),
        "digit_model": str(config.digit_model_path), "device": v3.device,
        "detector_names": v3.display_names, "display_class_ids": v3.display_class_ids,
        "digit_names": v3.digit_names},
        "configuration": {"detector_confidence": config.detector_confidence,
            "digit_confidence": config.digit_confidence, "ocr_confidence": config.ocr_confidence,
            "image_size": config.image_size, "crop_padding": config.crop_padding},
        "pipelines": {name: pipeline_summary(records, name) for name in ("legacy", "v2", "v3")},
        "v3_diagnostics": {
            "detected_images": sum(int((r.get("v3") or {}).get("detection_count") or 0) > 0 for r in records),
            "no_detection_images": sum((r.get("v3") or {}).get("status") == "NO_DETECTION" for r in records),
            "invalid_crops": sum((r.get("v3") or {}).get("status") == "INVALID_CROP" for r in records),
            "valid_rotation_candidate_images": sum(any(c.get("valid") for c in (r.get("v3") or {}).get("rotation_candidates", [])) for r in records),
            "rotation_candidates_recorded": sum(len((r.get("v3") or {}).get("rotation_candidates", [])) for r in records),
            "digit_prediction_images": sum(bool((r.get("v3") or {}).get("digit_detections")) for r in records),
            "digit_predictions_total": sum(len((r.get("v3") or {}).get("digit_detections", [])) for r in records),
            "digit_agreement_images": sum(bool((r.get("v3") or {}).get("digit_agreement")) for r in records),
            "digit_disagreement_images": sum("diagnostic_digit_detector_disagrees_with_rapidocr" in (r.get("v3") or {}).get("uncertainty_reasons", []) for r in records),
        },
        "verified_accuracy": exact_metrics(records, truth), "ground_truth_csv": str(truth_path) if truth else None,
        "failure_count": len(failures), "failures": failures,
        "contact_sheets": sheets, "elapsed_seconds": round(time.perf_counter() - started_all, 2)}
    (output / "summary.json").write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    (output / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    (output / "progress.json").unlink(missing_ok=True)
    print(json.dumps(json_safe(summary["pipelines"]), indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
