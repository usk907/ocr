"""Run reproducible offline V2/V3/V5 comparisons on fixed manifests only."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
import statistics
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.detector import DisplayDetector
from analysis.engine import RapidOCRAdapter
from analysis.model_runtime import create_rapidocr
from analysis.pipeline import DashboardAnalyzer
import analysis.pipeline as v2_pipeline_module
from analysis.v3_pipeline import V3Config, V3Pipeline
from analysis.v5_ensemble import (combine_evidence, should_invoke_v2,
                                  textual_mileage, v2_evidence, v3_completeness)


class CapturingDashboardAnalyzer(DashboardAnalyzer):
    """Instrument the existing V2 raw-collection hook without altering V2 code."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_raw_ocr = []
        self.last_internal = {}

    def collect_raw_ocr(self, *args, **kwargs):
        self.last_raw_ocr = super().collect_raw_ocr(*args, **kwargs)
        return self.last_raw_ocr

    def analyze(self, image):
        # Capture the existing V2 internal candidate semantics at its existing
        # finalization boundary. The module function is restored immediately;
        # the offline runner is deliberately sequential.
        with _V2_FINALIZE_CAPTURE_LOCK:
            self.last_internal = {}
            original_finalize = v2_pipeline_module.finalize
            def capture_finalize(result):
                self.last_internal = copy.deepcopy({k: result.get(k) for k in
                    ("candidateParameters", "parameters", "dashboardType", "tripPresence",
                     "tripReasons", "reasons")})
                return original_finalize(result)
            v2_pipeline_module.finalize = capture_finalize
            try:
                return super().analyze(image)
            finally:
                v2_pipeline_module.finalize = original_finalize


_V2_FINALIZE_CAPTURE_LOCK = threading.Lock()


_DAY_GAMMA = np.array([((i / 255.0) ** 1.6) * 255 for i in range(256)], dtype=np.uint8)
_NIGHT_GAMMA = np.array([((i / 255.0) ** 0.58) * 255 for i in range(256)], dtype=np.uint8)


def _enhance_contrast_sharp(image, clip_limit):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    merged = cv2.merge((cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_channel),
                        a_channel, b_channel))
    bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(bgr, (0, 0), 2.0)
    return cv2.addWeighted(bgr, 1.45, blur, -0.45, 0)


def enhance_adaptive(image, lighting):
    if lighting == "night":
        return _enhance_contrast_sharp(cv2.LUT(image, _NIGHT_GAMMA), 3.0)
    return _enhance_contrast_sharp(cv2.LUT(image, _DAY_GAMMA), 2.5)


def make_v2_recognizer(engine):
    def recognize(image):
        result = engine(image, use_cls=False)
        if not result or not result.txts:
            return []
        items = []
        for box, text, score in zip(result.boxes, result.txts, result.scores):
            items.append({"text": str(text), "confidence": float(score),
                          "box": np.asarray(box).tolist()})
        return items
    return recognize


def load_manifest_items(root: Path, set_name: str):
    if set_name == "review60":
        path = root / "benchmarks/v3_review_60_20261224/sample_manifest.json"
        obj = json.loads(path.read_text(encoding="utf-8"))
        return [{"set": "review60", "name": row["relative_path"],
                 "path": Path(row["original_path"]), "display_type": row.get("display_type"),
                 "human_mileage": None, "manifest_status": row.get("status")}
                for row in obj["items"]], str(path)
    if set_name == "failed22":
        path = root / "benchmarks/failed_odometer_batch_22/review_queue.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent
        return [{"set": "failed22", "name": row["image"], "path": base / row["image_path"],
                 "display_type": None, "human_mileage": row.get("ground_truth"),
                 "manifest_status": row.get("review_status")}
                for row in rows], str(path)
    if set_name == "verified20":
        path = root / "training/ground_truth/verified_200/verified_benchmark.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        test = [r for r in rows if r.get("split") == "test" and r.get("approved") is True
                and r.get("review_status") == "human_verified" and r.get("exact_mileage")]
        buckets = {"analog_odometer": [], "digital_odometer": []}
        for row in test:
            if row.get("odometer_type") in buckets: buckets[row["odometer_type"]].append(row)
        rng = random.Random(20261224)
        selected = []
        for kind in ("analog_odometer", "digital_odometer"):
            selected.extend(rng.sample(sorted(buckets[kind], key=lambda x: x["image_path"]), 10))
        selected.sort(key=lambda x: (x["odometer_type"], x["image_path"]))
        return [{"set": "verified20", "name": Path(r["image_path"]).name,
                 "path": root / r["image_path"], "display_type": r.get("odometer_type"),
                 "human_mileage": str(r["exact_mileage"]), "human_label_approved": True,
                 "reviewer": r.get("reviewer"), "ground_truth_source": r.get("ground_truth_source"),
                 "ground_truth_sha256": r.get("sha256"), "manifest_status": r.get("review_status"),
                 "split": r.get("split")} for r in selected], str(path)
    raise ValueError(set_name)


def json_safe(value):
    if isinstance(value, dict): return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def v2_top_reading(response):
    ev = v2_evidence(response)
    return (ev["odometer_candidate"]["mileage_text"] if ev.get("odometer_candidate") else None)


def draw_overlay(image, v2_result, v2_raw, v3_result, out_path):
    canvas = image.copy()
    # V3 detector box (red); crop boundaries (yellow).
    box = v3_result.get("selected_bbox")
    if box and len(box) == 4:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(canvas, f"V3 {v3_result.get('detector_confidence')}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    crop = v3_result.get("crop_bounds")
    if crop and len(crop) == 4:
        x1, y1, x2, y2 = map(int, crop)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 1)
    # V2 ONNX boxes (green), plus raw OCR boxes mapped by V2 to source pixels (cyan).
    for d in v2_result.get("displayDetections", []) if isinstance(v2_result, dict) else []:
        x, y, w, h = map(int, d.get("box", [0, 0, 0, 0]))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.putText(canvas, f"V2 {float(d.get('score', 0)):.2f}", (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)
    for d in v2_raw[:60]:
        poly = d.get("originalBox")
        if not poly or len(poly) < 4: continue
        points = np.asarray(poly, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [points], True, (255, 220, 0), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def make_contact_sheet(rows, base_dir: Path, set_name: str):
    w, h = 320, 245
    columns = 3
    cell_h = 285
    rows_n = max(1, math.ceil(len(rows) / columns))
    sheet = Image.new("RGB", (columns * w, rows_n * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        path = base_dir / row["overlay_relative"]
        try:
            im = Image.open(path).convert("RGB")
            im.thumbnail((w - 12, h - 12))
        except Exception:
            im = Image.new("RGB", (w - 12, h - 12), "#777")
        x, y = (i % columns) * w, (i // columns) * cell_h
        sheet.paste(im, (x + 6, y + 6))
        lines = [row["image"], f"V2: {row.get('v2_candidate') or '—'} | V3: {row.get('v3_candidate') or '—'}",
                 f"V5 {row['decision_category']} | fallback {row['v2_invoked']}"]
        draw.multiline_text((x + 6, y + h), "\n".join(lines), fill="black", spacing=2)
    target = base_dir / f"{set_name}_review_contact_sheet.jpg"
    sheet.save(target, quality=90)
    return str(target.relative_to(base_dir))


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def metrics(rows):
    n = len(rows)
    runtimes = {key: [float(r.get(key) or 0) for r in rows]
                for key in ("v2_runtime_ms", "v3_runtime_ms", "v5_runtime_ms")}
    def stats(values):
        ordered = sorted(values)
        p95 = ordered[max(0, math.ceil(.95 * len(ordered)) - 1)] if ordered else None
        return {"mean_ms": round(statistics.mean(values), 2) if values else None,
                "p95_ms": round(p95, 2) if p95 is not None else None}
    fallback = sum(bool(r.get("v2_invoked")) for r in rows)
    v2_reads = sum(bool(r.get("v2_candidate")) for r in rows)
    v3_reads = sum(bool(r.get("v3_candidate")) for r in rows)
    v5_reads = sum(bool(r.get("v5_candidate")) for r in rows)
    gt_rows = [r for r in rows if r.get("human_mileage") is not None and r.get("human_label_approved") is True]
    verified = {}
    if gt_rows:
        for model, candidate_key, accepted_key in (
            ("v2", "v2_candidate", "v2_accepted"),
            ("v3", "v3_candidate", "v3_accepted"),
            ("v5", "v5_candidate", "v5_accepted_as_correct"),
        ):
            exact = errors = chars = accepted = false_accepted = 0
            for r in gt_rows:
                truth = str(r["human_mileage"])
                prediction = r.get(candidate_key)
                prediction = "" if prediction is None else str(prediction)
                exact += prediction == truth
                errors += _edit_distance(prediction, truth)
                chars += len(truth)
                if bool(r.get(accepted_key)):
                    accepted += 1
                    false_accepted += prediction != truth
            verified[model] = {"exact_match_count": exact,
                "exact_match_accuracy": round(exact / len(gt_rows), 4),
                "conditional_exact_match_rate": round(exact / sum(bool(r.get(candidate_key)) for r in gt_rows), 4)
                    if any(bool(r.get(candidate_key)) for r in gt_rows) else None,
                "candidate_coverage_count": sum(bool(r.get(candidate_key)) for r in gt_rows),
                "character_error_rate": round(errors / max(1, chars), 4),
                "character_edit_distance_total": errors, "ground_truth_character_count": chars,
                "accepted_count": accepted, "false_accept_count": false_accepted,
                "false_acceptance_rate": round(false_accepted / accepted, 4) if accepted else None}
    result = {"images": n, "v2_reading_coverage": v2_reads, "v3_reading_coverage": v3_reads,
              "v5_candidate_coverage": v5_reads,
              "v2_review_required": sum(bool(r.get("v2_review_required")) for r in rows),
              "v3_review_required": sum(bool(r.get("v3_review_required")) for r in rows),
              "v5_review_required": sum(bool(r.get("v5_review_required")) for r in rows),
              "v2_fallback_invocations": fallback,
              "v2_fallback_activation_rate": round(fallback / n, 4) if n else None,
              "runtime": {key: stats(value) for key, value in runtimes.items()},
              "human_approved_readings": len(gt_rows),
              "verified_metrics": {"exact_match_accuracy": None, "character_error_rate": None,
                                   "false_acceptance_rate": None,
                                   "by_model": verified,
                                   "acceptance_definitions": {"v2": "status SUCCESS and redoRequired false",
                                       "v3": "CANDIDATE status (non-review candidate proxy; V3 has no API acceptance field)",
                                       "v5": "no automatic acceptance by design"},
                                   "note": ("Metrics calculated only on approved labels." if gt_rows else
                                            "No independently approved mileage labels were available; predictions and pre-existing proposals were not treated as ground truth.")}}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sets", nargs="+", choices=("review60", "failed22", "verified20"), default=("review60", "failed22", "verified20"))
    parser.add_argument("--limit", type=int, default=0, help="smoke limit per set; 0 runs complete fixed sets")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    if out.exists(): raise SystemExit(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)

    config_record = {
        "experiment": "V5 offline V2/V3 evidence ensemble",
        "v2": {"pipeline": "analysis.pipeline.DashboardAnalyzer",
               "display_detector": str(ROOT / "runs/odo_detector/weights/best.onnx"),
               "display_detector_threshold": 0.35, "output_format": "raw_xywh",
               "input_size": 640, "nms_threshold": 0.45, "limit": 3,
               "enhancement": "same adaptive gamma + CLAHE + unsharp-mask formula as service runtime"},
        "v3": {"pipeline": "analysis.v3_pipeline.V3Pipeline",
               "display_detector": str(ROOT / "models/odometer_round3_best.pt"),
               "digit_detector_diagnostic_only": str(ROOT / "models/weights.pt"),
               "recognition": "RapidOCR recognize_txt (recognition-only), four rotations",
               "detector_confidence": 0.15, "digit_confidence": 0.25, "image_size": 640,
               "device": args.device},
        "v5": {"fallback_policy": "invoke V2 on weak/no V3 detection, missing reading, incomplete crop/row, rotation conflict, or unclear ODO identity",
               "identity_policy": "V3 display-only class has no ODO/TRIP semantics; candidate requires V2 context. A matching TRIP value is identity conflict.",
               "candidate_comparison": "literal normalized mileage strings; preserve leading zeros and decimal placement",
               "decimal_policy": "capture V2 decimalStatus, decimalPlacementConfidence and explicit marker evidence; preserve V2 raw decimal OCR boxes/text and all four V3 rotation strings; compare literal decimal placement and force review on mismatch or ambiguous status",
               "automatic_acceptance": False},
        "sets": list(args.sets),
        "evaluation_host_runtime": {"device": args.device, "python_environment": ".venv"},
    }
    (out / "experiment_config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    rapid = create_rapidocr()
    v3_config = V3Config(ROOT / "models/odometer_round3_best.pt", ROOT / "models/weights.pt",
                         detector_confidence=0.15, digit_confidence=0.25,
                         image_size=640, device=args.device)
    v3 = V3Pipeline.load(v3_config, recognizer=rapid.recognize_txt)
    v2_detector = DisplayDetector(ROOT / "runs/odo_detector/weights/best.onnx", threshold=0.35,
                                  output_format="raw_xywh", class_ids=(0,), input_size=640,
                                  nms_threshold=0.45, limit=3)
    v2 = CapturingDashboardAnalyzer(RapidOCRAdapter(make_v2_recognizer(rapid)),
                                    enhance_adaptive, detector=v2_detector)
    output_rows = []
    all_manifest_sources = {}
    for set_name in args.sets:
        items, manifest_path = load_manifest_items(ROOT, set_name)
        all_manifest_sources[set_name] = manifest_path
        if set_name == "verified20":
            (out / "verified20_selection_manifest.json").write_text(
                json.dumps(json_safe([{k: item.get(k) for k in ("name", "path", "display_type", "human_mileage",
                    "human_label_approved", "reviewer", "ground_truth_source", "ground_truth_sha256", "split")}
                    for item in items]), indent=2), encoding="utf-8")
        if args.limit: items = items[:args.limit]
        for item in items:
            path = item["path"]
            if not path.is_absolute(): path = ROOT / path
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None: raise RuntimeError(f"Could not decode allowed manifest image: {path}")
            t = time.perf_counter(); v3_result = v3.analyze(image); v3_ms = (time.perf_counter() - t) * 1000
            v2_error = None; v2_result = {}; v2_raw = []
            t = time.perf_counter()
            try:
                v2_result = v2.analyze(image)
                v2_raw = list(v2.last_raw_ocr)
            except Exception as exc:
                v2_error = f"{type(exc).__name__}: {exc}"
            v2_ms = (time.perf_counter() - t) * 1000
            secondary = v2_evidence(v2_result, v2_raw, v2.last_internal)
            complete = v3_completeness(v3_result, image.shape)
            trigger_reasons = should_invoke_v2(v3_result, complete)
            # This baseline V2 call is reused as V5's conditional fallback evidence,
            # avoiding duplicate inference. V5 runtime counts the V2 pass only when
            # its trigger predicate fires.
            v5 = combine_evidence(v3_result, secondary if trigger_reasons else {},
                                  trigger_reasons, v3_ms, v2_ms if trigger_reasons else 0.0,
                                  image.shape)
            v3_text = textual_mileage(v3_result.get("selected_candidate"))
            v2_text = secondary.get("odometer_candidate", {}).get("mileage_text") if secondary.get("odometer_candidate") else None
            v2_review = bool(v2_result.get("redoRequired", True)) if not v2_error else True
            v3_review = bool(v3_result.get("review_required", True))
            basename = re.sub(r"[^A-Za-z0-9_.-]+", "_", item["name"])
            overlay_path = out / "overlays" / set_name / f"{basename}.jpg"
            draw_overlay(image, v2_result, v2_raw, v3_result, overlay_path)
            row = {"set": set_name, "image": item["name"], "image_path": str(path),
                   "manifest_status": item.get("manifest_status"), "display_type_estimate": item.get("display_type"),
                   "human_mileage": item.get("human_mileage"),
                   "human_label_approved": bool(item.get("human_label_approved", False)),
                   "human_reviewer": item.get("reviewer"),
                   "ground_truth_source": item.get("ground_truth_source"),
                   "ground_truth_sha256": item.get("ground_truth_sha256"),
                   "v2_candidate": v2_text, "v2_status": v2_result.get("status"),
                   "v2_satisfied": v2_result.get("satisfied"), "v2_review_required": v2_review,
                   "v2_accepted": bool(str(v2_result.get("status", "")).upper() == "SUCCESS"
                                       and not v2_result.get("redoRequired", True)),
                   "v2_candidate_parameters": v2_result.get("candidateParameters", []),
                   "v2_extracted_data": v2_result.get("extractedData", {}),
                   "v2_semantic_labels": secondary.get("semantic_label_evidence", []),
                   "v2_trip_values": secondary.get("trip_values", []),
                   "v2_raw_ocr_with_boxes_and_orientation": v2_raw,
                   "v2_internal_semantic": v2.last_internal,
                   "v2_display_detections": v2_result.get("displayDetections", []),
                   "v2_error": v2_error, "v2_runtime_ms": round(v2_ms, 2),
                   "v3_candidate": v3_text, "v3_status": v3_result.get("status"),
                   "v3_review_required": v3_review,
                   "v3_accepted": bool(v3_result.get("status") == "CANDIDATE" and v3_text),
                   "v3_detector_confidence": v3_result.get("detector_confidence"),
                   "v3_bbox": v3_result.get("selected_bbox"), "v3_crop_bounds": v3_result.get("crop_bounds"),
                   "v3_selected_orientation": v3_result.get("selected_angle"),
                   "v3_rotation_candidates": v3_result.get("rotation_candidates", []),
                   "v3_digit_diagnostic": v3_result.get("digit_model_reading"),
                   "v3_uncertainty_reasons": v3_result.get("uncertainty_reasons", []),
                   "v3_runtime_ms": round(v3_ms, 2),
                   "v5_candidate": v5.get("selected_candidate"),
                   "decision_category": v5["decision_category"],
                   "v5_review_required": True, "v5_accepted_as_correct": False,
                   "v2_invoked": bool(trigger_reasons), "v2_trigger_reasons": trigger_reasons,
                   "v5_runtime_ms": v5["runtime_ms"]["v5_total_ms"],
                   "v5_evidence_sufficient_for_candidate": v5["evidence_sufficient_for_candidate"],
                   "v5_decimal_evidence": v5["decimal_evidence"],
                   "v5_uncertainty_reasons": v5["uncertainty_reasons"],
                   "v5_trip_identity_conflict": v5["decision_category"] == "IDENTITY_CONFLICT",
                   "overlay_relative": str(overlay_path.relative_to(out)),
                   "v2_output": v2_result, "v3_output": v3_result, "v5_output": v5}
            output_rows.append(json_safe(row))
            print(f"{set_name} {len([r for r in output_rows if r['set']==set_name]):02d}/{len(items)} "
                  f"{item['name']} V2={v2_text or '-'} V3={v3_text or '-'} {v5['decision_category']}", flush=True)

    for set_name in args.sets:
        rows = [r for r in output_rows if r["set"] == set_name]
        (out / f"{set_name}_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        flat = []
        for r in rows:
            flat.append({k: (json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k))
                         for k in ("image", "manifest_status", "human_mileage", "human_label_approved",
                                   "human_reviewer", "ground_truth_source", "v2_candidate", "v2_status",
                                   "v2_satisfied", "v2_accepted", "v2_review_required", "v2_runtime_ms", "v3_candidate",
                                   "v3_status", "v3_accepted", "v3_review_required", "v3_detector_confidence", "v3_bbox",
                                   "v3_crop_bounds", "v3_selected_orientation", "v3_digit_diagnostic",
                                   "v3_runtime_ms", "decision_category", "v5_candidate", "v5_review_required",
                                   "v2_invoked", "v2_trigger_reasons", "v5_runtime_ms", "v5_decimal_evidence",
                                   "v5_uncertainty_reasons", "v2_trip_values",
                                   "v2_error", "overlay_relative")})
        if flat:
            with (out / f"{set_name}_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
        make_contact_sheet(rows, out, set_name)
        disagreements = [r for r in rows if (r.get("v2_candidate") != r.get("v3_candidate")
                                               or r.get("decision_category") in ("CONFLICT_REVIEW", "IDENTITY_CONFLICT"))]
        (out / f"{set_name}_disagreements.json").write_text(json.dumps(disagreements, indent=2), encoding="utf-8")
        with (out / f"{set_name}_disagreements.csv").open("w", newline="", encoding="utf-8-sig") as f:
            fields = ["image", "v2_candidate", "v3_candidate", "decision_category", "v2_trip_values",
                      "v2_trigger_reasons", "v3_status", "v2_status"]
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for r in disagreements:
                writer.writerow({k: json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), list) else r.get(k)
                                 for k in fields})

    summary = {"experiment": "V5 offline V2/V3 evidence ensemble", "models": {
        "v3_display_detector": str(ROOT / "models/odometer_round3_best.pt"),
        "v3_digit_diagnostic_only": str(ROOT / "models/weights.pt"),
        "v2_display_detector": str(ROOT / "runs/odo_detector/weights/best.onnx"),
        "device": args.device}, "manifests": all_manifest_sources,
        "sets": {name: metrics([r for r in output_rows if r["set"] == name]) for name in args.sets},
        "combined": metrics(output_rows), "decision_categories": {
            category: sum(r["decision_category"] == category for r in output_rows)
            for category in ("AGREEMENT_CANDIDATE", "V2_ONLY_CANDIDATE", "V3_ONLY_CANDIDATE",
                             "CONFLICT_REVIEW", "IDENTITY_CONFLICT", "NO_READING")},
        "ground_truth_policy": "Only independently human-approved readings count for exact match, CER, or false acceptance. Existing model proposals and prior predictions remain unapproved.",
        "limitations": ["V3 detects a display region but does not independently classify ODO versus TRIP; unclear identity triggers V2.",
                        "V2 and V3 OCR are correlated where both use RapidOCR; agreement is not independent proof.",
                        "V2 candidate identity fields are preserved as the existing public response exposes them; raw spatial OCR labels and boxes are separately retained via the analyzer collection hook.",
                        "No approved labels are present in the 60-image review manifest or 22-image failure review queue."]}
    (out / "summary.json").write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    (out / "README.md").write_text(f"""# V5 ensemble evaluation\n\nGenerated offline from fixed manifests. Image count: {len(output_rows)}.\n\nV3 uses RapidOCR recognition-only after the Round 3 detector crop; `weights.pt` is diagnostic only. V2 is the existing context-aware `DashboardAnalyzer` with its configured ONNX display detector. V5 calls the V2 evidence path only when the V3 trigger predicates require it. The V3 display detector has no ODO-versus-TRIP class, so a numeric V3 result without explicit semantic identity remains a fallback trigger.\n\nEvery V5 output remains review-required and `accepted_as_correct=false`; exact match, CER, and false acceptance are null because these manifests contain no independently approved mileage labels. See `summary.json`, per-image CSV/JSON, disagreement reports, overlays, and contact sheets.\n\nOutput preserves all source V2 and V3 records independently.\n""", encoding="utf-8")
    print("Summary:", out / "summary.json")


if __name__ == "__main__":
    main()
