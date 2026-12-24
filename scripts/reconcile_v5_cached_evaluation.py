"""Correct V5 fallback predicates from cached same-run V2/V3 outputs only."""
import argparse
import csv
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.v5_ensemble import combine_evidence, should_invoke_v2, v2_evidence, v3_completeness
from scripts.evaluate_v5_ensemble import make_contact_sheet, metrics


def write_csv(out, set_name, rows):
    fields = ["image", "manifest_status", "human_mileage", "v2_candidate", "v2_status",
              "human_label_approved", "v2_satisfied", "v2_accepted", "v2_review_required", "v2_runtime_ms", "v3_candidate",
              "v3_status", "v3_accepted", "v3_review_required", "v3_detector_confidence", "v3_bbox",
              "v3_crop_bounds", "v3_selected_orientation", "v3_digit_diagnostic", "v3_runtime_ms",
              "decision_category", "v5_candidate", "v5_review_required", "v2_invoked",
              "v2_trigger_reasons", "v5_runtime_ms", "v5_decimal_evidence", "v5_uncertainty_reasons",
              "v2_trip_values", "v2_error", "overlay_relative"]
    with (out / f"{set_name}_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), (list, dict))
                             else r.get(k) for k in fields})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT / "benchmarks/v5_ensemble_20261224")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sets", nargs="+", choices=("review60", "failed22", "verified20"),
                   default=("review60", "failed22"))
    args = p.parse_args()
    source = args.source if args.source.is_absolute() else ROOT / args.source
    out = args.out if args.out.is_absolute() else ROOT / args.out
    if not source.is_dir(): raise SystemExit(f"Source evaluation missing: {source}")
    if out.exists(): raise SystemExit(f"Refusing to overwrite existing output: {out}")
    shutil.copytree(source, out)
    source_config = source / "experiment_config.json"
    if source_config.is_file():
        shutil.copy2(source_config, out / source_config.name)
    all_rows = []
    set_names = list(args.sets)
    for name in set_names:
        path = out / f"{name}_results.json"
        if not path.exists(): continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            primary = row["v3_output"]
            secondary = v2_evidence(row.get("v2_output"), row.get("v2_raw_ocr_with_boxes_and_orientation", []))
            image = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Source image unavailable during cached re-arbitration: {row['image_path']}")
            image_shape = image.shape
            reasons = should_invoke_v2(primary, v3_completeness(primary, image_shape))
            v5 = combine_evidence(primary, secondary if reasons else {}, reasons,
                                  row.get("v3_runtime_ms", 0),
                                  row.get("v2_runtime_ms", 0) if reasons else 0,
                                  image_shape)
            row.update({"v2_candidate": secondary.get("odometer_candidate", {}).get("mileage_text")
                        if secondary.get("odometer_candidate") else None,
                        "v2_satisfied": secondary.get("satisfied"),
                        "v2_accepted": bool(str(row.get("v2_status", "")).upper() == "SUCCESS"
                                            and not row.get("v2_output", {}).get("redoRequired", True)),
                        "v3_accepted": bool(row.get("v3_status") == "CANDIDATE" and row.get("v3_candidate")),
                        "v2_trip_values": secondary.get("trip_values", []),
                        "decision_category": v5["decision_category"],
                        "v5_candidate": v5.get("selected_candidate"), "v2_invoked": bool(reasons),
                        "v2_trigger_reasons": reasons, "v5_runtime_ms": v5["runtime_ms"]["v5_total_ms"],
                        "v5_decimal_evidence": v5["decimal_evidence"],
                        "v5_uncertainty_reasons": v5["uncertainty_reasons"],
                        "v5_evidence_sufficient_for_candidate": v5["evidence_sufficient_for_candidate"],
                        "v5_review_required": True, "v5_accepted_as_correct": False,
                        "v5_output": v5})
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        all_rows.extend(rows)
        write_csv(out, name, rows)
        disagreements = [r for r in rows if r.get("v2_candidate") != r.get("v3_candidate")
                         or r.get("decision_category") in ("CONFLICT_REVIEW", "IDENTITY_CONFLICT")]
        (out / f"{name}_disagreements.json").write_text(json.dumps(disagreements, indent=2), encoding="utf-8")
        with (out / f"{name}_disagreements.csv").open("w", newline="", encoding="utf-8-sig") as f:
            fields = ["image", "v2_candidate", "v3_candidate", "decision_category", "v2_trip_values",
                      "v2_trigger_reasons", "v3_status", "v2_status"]
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for r in disagreements:
                writer.writerow({k: json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), list)
                                 else r.get(k) for k in fields})
        make_contact_sheet(rows, out, name)
    old = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    old["sets"] = {name: metrics([r for r in all_rows if r["set"] == name]) for name in set_names
                    if any(r["set"] == name for r in all_rows)}
    old["combined"] = metrics(all_rows)
    old["decision_categories"] = {c: sum(r["decision_category"] == c for r in all_rows)
        for c in ("AGREEMENT_CANDIDATE", "V2_ONLY_CANDIDATE", "V3_ONLY_CANDIDATE",
                  "CONFLICT_REVIEW", "IDENTITY_CONFLICT", "NO_READING")}
    old["postprocess_note"] = "V2 and V3 inference results were reused from the source evaluation; only V5 trigger arbitration was corrected so every missing V3 candidate invokes V2. Runtime is recomputed from the measured V2/V3 per-image times."
    (out / "summary.json").write_text(json.dumps(old, indent=2), encoding="utf-8")
    config_path = out / "experiment_config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.setdefault("v5", {})["decimal_policy"] = "capture V2 decimalStatus, decimalPlacementConfidence and explicit marker evidence; preserve V2 raw decimal OCR boxes/text and all four V3 rotation strings; compare literal decimal placement and force review on mismatch or ambiguous status"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "README.md").write_text("# V5 ensemble corrected cached evaluation\n\nThis version preserves raw model outputs and overlays from the source run. It recomputes V5 arbitration from those outputs, including fallback when a V3 selected reading is missing and decimal-placement disagreement/ambiguity checks. Decimal points remain part of the literal mileage string; V2 decimal-wheel signals and raw V2/V3 text evidence are retained. No model inference was repeated. The source run remains unchanged. See `summary.json` for invocation frequency, runtime, coverage and verified metrics where approved labels exist.\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "images": len(all_rows), "summary": old["combined"],
                      "categories": old["decision_categories"]}, indent=2))


if __name__ == "__main__": main()
