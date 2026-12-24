"""Offline hybrid V4 experiment on the existing 60-image review manifest."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from analysis.hybrid_v4 import HybridV4Pipeline
from analysis.v4_primary import ExperimentalConfig, V4DetectorPrimary


def pipeline_stats(rows, key):
    vals = [r[key].get("selected_candidate") for r in rows]
    rt = [r[key].get("processing_time_ms") for r in rows if r[key].get("processing_time_ms") is not None]
    n = len(rows)
    return {"images": n, "reading_coverage_count": sum(v is not None for v in vals),
            "reading_coverage": sum(v is not None for v in vals) / n if n else None,
            "valid_format_coverage_count": sum(isinstance(v, str) and v and all(c.isdigit() or c == "." for c in v) for v in vals),
            "review_required_count": sum(bool(r[key].get("review_required", True)) for r in rows),
            "review_required_rate": sum(bool(r[key].get("review_required", True)) for r in rows) / n if n else None,
            "mean_inference_ms": statistics.mean(rt) if rt else None,
            "p95_inference_ms": float(np.percentile(rt, 95)) if rt else None,
            "statuses": dict(Counter(r[key].get("status", "UNKNOWN") for r in rows))}


def legacy_call_factory(legacy_main, timeout_seconds):
    def call(image, context):
        image_path = Path(context["path"])
        image_bytes = image_path.read_bytes()
        started = time.perf_counter()
        deadline = time.monotonic() + timeout_seconds
        source = {"source": "offline_hybrid_v4", "image": image_path.name}
        callback = lambda: legacy_main._process_legacy(
            image_bytes, source, "odometer", started, deadline)
        try:
            return asyncio.run(legacy_main.dashboard_worker.run(callback, deadline))
        except Exception as exc:
            if getattr(exc, "status_code", None) == 504:
                raise TimeoutError(str(exc)) from exc
            raise
    return call


def metric(rows, key):
    vals = [r[key].get("processing_time_ms") for r in rows if r[key].get("processing_time_ms") is not None]
    return {"mean_ms": statistics.mean(vals) if vals else None,
            "p95_ms": float(np.percentile(vals, 95)) if vals else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "benchmarks/v3_review_60_20261224/sample_manifest.json")
    p.add_argument("--old-results", type=Path, default=ROOT / "benchmarks/v3_full_only_20261224/results.json")
    p.add_argument("--previous-experiment", type=Path, default=ROOT / "benchmarks/v3_experimental_60_20261224_v2/results.json")
    p.add_argument("--previous-diagnostic-cases", type=Path, default=ROOT / "benchmarks/v3_experimental_60_20261224_v2/diagnostic_cases.json")
    p.add_argument("--labels", type=Path, default=ROOT / "benchmarks/v3_review_60_20261224/human_labels.json")
    p.add_argument("--output", type=Path, default=ROOT / "benchmarks/v4_hybrid_60_20261224")
    p.add_argument("--detector", type=Path, default=ROOT / "models/odometer_round3_best.pt")
    p.add_argument("--digit-model", type=Path, default=ROOT / "models/weights.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--fallback-timeout", type=float, default=90.0)
    p.add_argument("--max-regions", type=int, default=5)
    args = p.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    old_rows = json.loads(args.old_results.read_text(encoding="utf-8"))
    old = {r["relative_path"]: r["v3"] for r in old_rows}
    prior_exp_rows = json.loads(args.previous_experiment.read_text(encoding="utf-8")) if args.previous_experiment.is_file() else []
    prior_exp = {r["relative_path"]: r["experimental_v3"] for r in prior_exp_rows}
    prior_diag_rows = json.loads(args.previous_diagnostic_cases.read_text(encoding="utf-8")) if args.previous_diagnostic_cases.is_file() else []
    prior_exp_by_name = {Path(r["image"]).name: r.get("experimental_v3") for r in prior_diag_rows if r.get("experimental_v3")}
    items = manifest["items"]
    if len(items) != 60 or len({x["relative_path"] for x in items}) != 60:
        raise SystemExit("Expected exactly 60 unique manifest paths")
    from rapidocr import RapidOCR
    engine = RapidOCR()
    config = ExperimentalConfig(args.detector.resolve(), args.digit_model.resolve(),
        device=args.device, max_regions=max(1, args.max_regions))
    primary = V4DetectorPrimary.load(config, recognizer=engine.recognize_txt)
    # Import and call the existing local legacy implementation. No HTTP endpoint
    # is called and no endpoint/module implementation is changed.
    import main as legacy_main
    fallback = legacy_call_factory(legacy_main, args.fallback_timeout)
    hybrid = HybridV4Pipeline(primary, fallback, args.fallback_timeout)
    rows = []
    for i, item in enumerate(items, 1):
        image = cv2.imread(item["original_path"], cv2.IMREAD_COLOR)
        if image is None:
            v4 = {"primary": {"status": "SOURCE_UNREADABLE", "selected_candidate": None,
                    "review_required": True, "diagnostic_failure_categories": ["SOURCE_UNREADABLE"]},
                  "fallback": {"invoked": False, "relation": "not_invoked", "candidate": None,
                    "invocation_reasons": ["source_unreadable"], "incremental_runtime_ms": 0.0},
                  "selected_candidate": None, "status": "SOURCE_UNREADABLE", "review_required": True,
                  "primary_runtime_ms": 0.0, "fallback_incremental_runtime_ms": 0.0,
                  "total_runtime_ms": 0.0, "fallback_invoked": False}
        else:
            v4 = hybrid.analyze(image, {"path": item["original_path"]})
            v4["primary"]["processing_time_ms"] = v4["primary_runtime_ms"]
            v4["processing_time_ms"] = v4["total_runtime_ms"]
        path = item["relative_path"]
        old_v3 = old[path]
        prev = prior_exp.get(path)
        rows.append({"relative_path": path, "manifest_status": item["status"], "old_v3": old_v3,
            "previous_experimental_v3": prev, "hybrid_v4": v4,
            "comparison": {"old_v3_to_v4_prediction_changed": old_v3.get("selected_candidate") != v4.get("selected_candidate"),
                "old_v3_to_v4_status_changed": old_v3.get("status") != v4.get("status"),
                "old_v3_to_v4_review_changed": bool(old_v3.get("review_required", True)) != bool(v4.get("review_required", True)),
                "previous_experiment_prediction_changed": bool(prev is not None and prev.get("selected_candidate") != v4["primary"].get("selected_candidate")),
                "primary_box_changed": old_v3.get("selected_bbox") != v4["primary"].get("selected_bbox"),
                "primary_crop_changed": old_v3.get("crop_bounds") != v4["primary"].get("crop_bounds")}})
        if i % 10 == 0 or i == len(items): print(f"Processed {i}/60")

    input_root = Path(json.loads((args.old_results.parent / "summary.json").read_text(encoding="utf-8"))["input_directory"])
    old_by_name = {Path(r["relative_path"]).name: (r["relative_path"], r["v3"]) for r in old_rows}
    prev_by_name = {Path(r["relative_path"]).name: r.get("experimental_v3") for r in prior_exp_rows}
    prev_by_name.update(prior_exp_by_name)
    in_primary = {Path(r["relative_path"]).name for r in rows}
    supplemental = []
    for name in ("od19.jpg", "od51.jpg", "od32.jpg", "od92.jpg", "ODO V 17.jpg"):
        if name in in_primary or name not in old_by_name:
            continue
        relative, old_v3 = old_by_name[name]
        image_path = input_root / Path(relative)
        if not image_path.is_file():
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        v4 = hybrid.analyze(image, {"path": str(image_path)}) if image is not None else {
            "primary": {"status": "SOURCE_UNREADABLE", "selected_candidate": None, "review_required": True},
            "fallback": {"invoked": False, "relation": "not_invoked", "candidate": None,
                         "invocation_reasons": ["source_unreadable"], "incremental_runtime_ms": 0.0},
            "selected_candidate": None, "status": "SOURCE_UNREADABLE", "review_required": True,
            "primary_runtime_ms": 0.0, "fallback_incremental_runtime_ms": 0.0,
            "total_runtime_ms": 0.0, "fallback_invoked": False}
        if image is not None:
            v4["primary"]["processing_time_ms"] = v4["primary_runtime_ms"]
            v4["processing_time_ms"] = v4["total_runtime_ms"]
        supplemental.append({"relative_path": relative, "old_v3": old_v3,
            "previous_experimental_v3": prev_by_name.get(name), "hybrid_v4": v4,
            "prediction_changed": old_v3.get("selected_candidate") != v4.get("selected_candidate"),
            "status_changed": old_v3.get("status") != v4.get("status"),
            "primary_box_changed": old_v3.get("selected_bbox") != v4.get("primary", {}).get("selected_bbox")})
    (out / "supplemental_diagnostics.json").write_text(
        json.dumps(supplemental, indent=2, ensure_ascii=False), encoding="utf-8")

    (out / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = ["relative_path", "old_v3_prediction", "v4_primary_prediction", "fallback_candidate", "fallback_relation",
        "fallback_invoked", "fallback_reasons", "old_v3_status", "v4_status", "v4_review_required",
        "old_v3_angle", "v4_angle", "old_v3_bbox", "v4_bbox", "old_v3_crop", "v4_crop",
        "primary_runtime_ms", "fallback_runtime_ms", "total_runtime_ms"]
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            a, h = r["old_v3"], r["hybrid_v4"]; prim = h["primary"]; fb = h["fallback"]
            w.writerow({"relative_path": r["relative_path"], "old_v3_prediction": a.get("selected_candidate"),
                "v4_primary_prediction": h.get("selected_candidate"), "fallback_candidate": fb.get("candidate"),
                "fallback_relation": fb.get("relation"), "fallback_invoked": fb.get("invoked"),
                "fallback_reasons": ";".join(fb.get("invocation_reasons", [])), "old_v3_status": a.get("status"),
                "v4_status": h.get("status"), "v4_review_required": h.get("review_required"),
                "old_v3_angle": a.get("selected_angle"), "v4_angle": prim.get("selected_angle"),
                "old_v3_bbox": json.dumps(a.get("selected_bbox")), "v4_bbox": json.dumps(prim.get("selected_bbox")),
                "old_v3_crop": json.dumps(a.get("crop_bounds")), "v4_crop": json.dumps(prim.get("crop_bounds")),
                "primary_runtime_ms": h.get("primary_runtime_ms"), "fallback_runtime_ms": fb.get("incremental_runtime_ms"),
                "total_runtime_ms": h.get("total_runtime_ms")})

    fallback_rows = [r for r in rows if r["hybrid_v4"]["fallback"].get("invoked")]
    relation_counts = Counter(r["hybrid_v4"]["fallback"].get("relation") for r in fallback_rows)
    labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels.is_file() else []
    approved = [x for x in labels if x.get("decision") == "APPROVED"]
    primary_rows = [{"primary": r["hybrid_v4"]["primary"]} for r in rows]
    primary_stats = pipeline_stats([{"primary": r["hybrid_v4"]["primary"]} for r in rows], "primary")
    v4_stats = pipeline_stats([{"v4": {"selected_candidate": r["hybrid_v4"].get("selected_candidate"),
        "status": r["hybrid_v4"].get("status"), "review_required": r["hybrid_v4"].get("review_required"),
        "processing_time_ms": r["hybrid_v4"].get("total_runtime_ms")}} for r in rows], "v4")
    old_stats = pipeline_stats([{"old": r["old_v3"]} for r in rows], "old")
    summary = {"manifest": str(args.manifest.resolve()), "images": len(rows),
        "fallback_implementation": "main._process_legacy via existing serialized dashboard_worker; full-image decode, OCR and parse_odometer semantic extraction",
        "models": {"detector": str(config.detector_path), "digit_model_diagnostic_only": str(config.digit_model_path), "device": primary.device},
        "old_v3": old_stats, "v4_primary": primary_stats, "hybrid_v4_primary_output": v4_stats,
        "fallback_invocation_count": len(fallback_rows), "fallback_activation_rate": len(fallback_rows)/len(rows),
        "fallback_relation_counts": dict(relation_counts),
        "fallback_additional_evidence_count": relation_counts.get("additional_evidence", 0),
        "fallback_conflict_count": relation_counts.get("conflicts", 0),
        "fallback_timeout_count": relation_counts.get("timeout", 0)+relation_counts.get("timeout_after_return", 0),
        "fallback_error_count": relation_counts.get("recoverable_error", 0),
        "fallback_runtime": metric([{"fallback": {"processing_time_ms": r["hybrid_v4"]["fallback"].get("incremental_runtime_ms") if r["hybrid_v4"]["fallback"].get("invoked") else None}} for r in rows], "fallback"),
        "mean_incremental_fallback_ms_all_images": statistics.mean(r["hybrid_v4"].get("fallback_incremental_runtime_ms", 0) for r in rows),
        "prediction_changes_vs_original_v3": sum(r["comparison"]["old_v3_to_v4_prediction_changed"] for r in rows),
        "status_changes_vs_original_v3": sum(r["comparison"]["old_v3_to_v4_status_changed"] for r in rows),
        "review_changes_vs_original_v3": sum(r["comparison"]["old_v3_to_v4_review_changed"] for r in rows),
        "primary_box_changes_vs_original_v3": sum(r["comparison"]["primary_box_changed"] for r in rows),
        "primary_crop_changes_vs_original_v3": sum(r["comparison"]["primary_crop_changed"] for r in rows),
        "approved_human_reading_count": len(approved), "accuracy_metrics": None if not approved else "Use approved-only metric calculation; no unapproved outputs are labels.",
        "orientation": {"all_four_primary_rotation_candidates_preserved": all(len(r["hybrid_v4"]["primary"].get("rotation_candidates", [])) == 4 for r in rows if r["hybrid_v4"]["primary"].get("detections")),
            "orientation_proposal_source": "OpenCV text-row projection geometry plus legacy semantic parser passUsed when fallback runs",
            "note": "Projection geometry is diagnostic and cannot distinguish 0 vs 180 or 90 vs 270. No standalone orientation classifier was found; no orientation accuracy is asserted without approved labels."},
        "ground_truth_note": "Fallback readings and model predictions are evidence only. No unapproved candidate was used as ground truth.",
        "diagnostic_cases": {name: next((r for r in rows if Path(r["relative_path"]).name == name),
            next((r for r in supplemental if Path(r["relative_path"]).name == name), None)) for name in
            ("od19.jpg", "od51.jpg", "od32.jpg", "od92.jpg", "ODO V 17.jpg")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("old_v3", "hybrid_v4_primary_output", "fallback_invocation_count",
        "fallback_activation_rate", "fallback_relation_counts", "prediction_changes_vs_original_v3",
        "mean_incremental_fallback_ms_all_images")}, indent=2))


if __name__ == "__main__": main()
