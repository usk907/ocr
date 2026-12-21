"""Resumable Phase A baseline runner for the 31 targeted faulty odometer images.

Reuses the direct-invocation pattern from benchmarks/faulty_odo_analysis/run.py
with experimental/additional-recovery flags forced off.
"""

import argparse
import asyncio
import csv
import hashlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

# Enforce production-equivalent baseline flags before importing runtime modules.
for _flag in (
    "OCR_VISUAL_SHADOW",
    "OCR_VISUAL_ADAPTIVE",
    "OCR_EXPERIMENTAL_RANKING",
    "OCR_ADDITIONAL_RECOVERY",
    "OCR_ADDITIONAL_RECOVERY_SHADOW",
):
    os.environ[_flag] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from starlette.datastructures import UploadFile

import main
from analysis import reliability

OUT_DIR = Path(__file__).resolve().parent
IMAGES_DIR = OUT_DIR / "images_31"
JSONL_PATH = OUT_DIR / "baseline_results.jsonl"
CSV_PATH = OUT_DIR / "baseline_results.csv"
ERRORS_PATH = OUT_DIR / "baseline_errors.csv"
DIAG_MD_PATH = OUT_DIR / "baseline_execution_diagnostics.md"
SUMMARY_MD_PATH = OUT_DIR / "baseline_summary.md"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def _trial_summary(t: Any) -> Dict[str, Any]:
    odo = t.odo or {}
    pick = t.pick or {}
    strength_val = None
    try:
        strength_val = round(float(t.strength()), 4)
    except Exception:
        strength_val = None
    cands = []
    for c in (t.evidence or {}).get("candidates", []) or []:
        cands.append({
            "raw": c.get("raw"),
            "value": c.get("value"),
            "digits": c.get("digits"),
            "confidence": c.get("confidence"),
            "box": c.get("box"),
            "decimal_status": c.get("decimal_status"),
            "from_odo_box": c.get("from_odo_box"),
            "from_trip_box": c.get("from_trip_box"),
            "has_unit": c.get("has_unit"),
            "suspected_clipped": c.get("suspected_clipped"),
            "suspected_noisy": c.get("suspected_noisy"),
        })
    return {
        "name": t.name,
        "family": t.family,
        "orientation": t.orientation,
        "strength": strength_val,
        "odometer": odo,
        "trip": (t.fields or {}).get("trip"),
        "pick_value": pick.get("value"),
        "pick_box": pick.get("box"),
        "labels": len((t.evidence or {}).get("labels", [])),
        "km_anchor": bool((t.evidence or {}).get("km_anchor")),
        "dial": bool((t.evidence or {}).get("dial")),
        "detections": t.detections,
        "candidates": cands,
    }


def run_single(path: Path) -> Dict[str, Any]:
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    captured: Dict[str, Any] = {
        "ocr_passes": [],
        "trials": [],
        "chosen_name": None,
        "cropped_triggered": False,
        "crop_diagnostics": None,
    }

    def profiler(frame, event, arg):
        if event != "return":
            return
        code = frame.f_code
        if code is main.run_ocr.__code__:
            parent_locals = frame.f_back.f_locals if frame.f_back else {}
            captured["ocr_passes"].append({
                "index": len(captured["ocr_passes"]),
                "angle": parent_locals.get("angle"),
                "detections": arg,
            })
        elif code is reliability.read_dashboard.__code__:
            locs = frame.f_locals
            trials = locs.get("trials") or []
            captured["trials"] = [_trial_summary(t) for t in trials]
            best = locs.get("best")
            captured["chosen_name"] = getattr(best, "name", None)
            if "crop_diagnostics" in locs and isinstance(locs.get("crop_diagnostics"), dict):
                diag = dict(locs["crop_diagnostics"])
                diag.pop("image", None)
                captured["crop_diagnostics"] = diag
                captured["cropped_triggered"] = True

    t0 = time.perf_counter()
    error_tb = None
    response = None
    try:
        sys.setprofile(profiler)
        response = asyncio.run(
            main.analyze_image(
                request=None,
                file=UploadFile(file=io.BytesIO(data), filename=path.name),
                url=None,
                image_url=None,
                doc_type="odometer",
            )
        )
    except Exception:
        error_tb = traceback.format_exc()
    finally:
        sys.setprofile(None)
    wall_sec = round(time.perf_counter() - t0, 4)

    extracted_odo = ((response or {}).get("extractedData") or {}).get("odometer") or {}
    cands = (response or {}).get("candidateParameters") or []
    odo_cand = next((c for c in cands if c.get("field") == "odometer"), {}) or {}
    odo_meta = extracted_odo if extracted_odo.get("value") is not None else odo_cand

    rankings = sorted(
        [
            {
                "name": t["name"],
                "family": t["family"],
                "orientation": t["orientation"],
                "strength": t["strength"],
                "value": (t.get("odometer") or {}).get("value"),
                "confidence": (t.get("odometer") or {}).get("confidence"),
                "decimalStatus": (t.get("odometer") or {}).get("decimalStatus"),
            }
            for t in captured["trials"]
        ],
        key=lambda x: (x["strength"] is not None, x["strength"] or -999),
        reverse=True,
    )

    return {
        "image": path.name,
        "sha256": sha,
        "width": int(img.shape[1]) if img is not None else None,
        "height": int(img.shape[0]) if img is not None else None,
        "error": error_tb,
        "wall_sec": wall_sec,
        "response": response,
        "selected_orientation": (
            next((t["orientation"] for t in captured["trials"] if t["name"] == (response or {}).get("passUsed")), None)
        ),
        "preprocessing_variants": [t["name"] for t in captured["trials"]] or [p["index"] for p in captured["ocr_passes"]],
        "ocr_passes": captured["ocr_passes"],
        "trials": captured["trials"],
        "candidate_rankings": rankings,
        "cropped_triggered": captured["cropped_triggered"],
        "extracted_reading": extracted_odo.get("value"),
        "candidate_reading": odo_cand.get("value"),
        "ocr_confidence": odo_meta.get("ocrConfidence"),
        "final_confidence": odo_meta.get("confidence"),
        "decimal_placement_confidence": odo_meta.get("decimalPlacementConfidence"),
        "decimal_status": odo_meta.get("decimalStatus"),
        "requires_review": odo_meta.get("requiresReview"),
        "redo_required": (response or {}).get("redoRequired"),
        "status": (response or {}).get("status"),
        "pass_used": (response or {}).get("passUsed"),
        "processing_time_sec": (response or {}).get("processingTimeSec"),
    }


def write_reports(records: List[Dict[str, Any]]) -> None:
    csv_fields = [
        "image",
        "sha256",
        "extracted_reading",
        "candidate_reading",
        "status",
        "redo_required",
        "requires_review",
        "final_confidence",
        "ocr_confidence",
        "decimal_placement_confidence",
        "decimal_status",
        "pass_used",
        "selected_orientation",
        "raw_detection_count",
        "candidate_count",
        "processing_time_sec",
        "wall_sec",
        "error",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in records:
            resp = r.get("response") or {}
            w.writerow({
                "image": r["image"],
                "sha256": r["sha256"],
                "extracted_reading": r["extracted_reading"],
                "candidate_reading": r["candidate_reading"],
                "status": r["status"],
                "redo_required": r["redo_required"],
                "requires_review": r["requires_review"],
                "final_confidence": r["final_confidence"],
                "ocr_confidence": r["ocr_confidence"],
                "decimal_placement_confidence": r["decimal_placement_confidence"],
                "decimal_status": r["decimal_status"],
                "pass_used": r["pass_used"],
                "selected_orientation": r["selected_orientation"],
                "raw_detection_count": len(resp.get("allDetectedData") or []),
                "candidate_count": len(resp.get("candidateParameters") or []),
                "processing_time_sec": r["processing_time_sec"],
                "wall_sec": r["wall_sec"],
                "error": (r["error"] or "").splitlines()[-1] if r["error"] else "",
            })

    err_rows = [r for r in records if r.get("error")]
    with ERRORS_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "sha256", "error"])
        w.writeheader()
        for r in err_rows:
            w.writerow({"image": r["image"], "sha256": r["sha256"], "error": r["error"]})

    # Legacy baseline_results.json compatibility copy
    (OUT_DIR / "baseline_results.json").write_text(
        json.dumps(records, default=_json_default, indent=2),
        encoding="utf-8",
    )

    ok = [r for r in records if not r.get("error")]
    succ = [r for r in ok if str(r.get("status", "")).lower() == "success"]
    redo = [r for r in ok if str(r.get("status", "")).lower() == "redo"]
    non_null_ext = [r for r in ok if r.get("extracted_reading") is not None]
    null_ext = [r for r in ok if r.get("extracted_reading") is None]
    latencies = [float(r["wall_sec"]) for r in ok if r.get("wall_sec") is not None]
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    max_lat = max(latencies) if latencies else 0.0

    DIAG_MD_PATH.write_text(
        "\n".join([
            "# Baseline Execution Diagnostics",
            "",
            f"- Runner: `benchmarks/additional_recovery_v1/run_baseline.py` (reusing direct `main.analyze_image` invocation pattern from `benchmarks/faulty_odo_analysis/run.py`)",
            "- Env flags forced OFF: `OCR_VISUAL_SHADOW=0`, `OCR_VISUAL_ADAPTIVE=0`, `OCR_EXPERIMENTAL_RANKING=0`, `OCR_ADDITIONAL_RECOVERY=0`, `OCR_ADDITIONAL_RECOVERY_SHADOW=0`",
            f"- Total images queued: {len(records)}",
            f"- Completed without exception: {len(ok)}",
            f"- Execution errors: {len(err_rows)}",
            f"- Cropped-odometer fallback triggered: {sum(1 for r in ok if r.get('cropped_triggered'))}",
            f"- Mean wall latency: {mean_lat:.3f}s (max {max_lat:.3f}s)",
        ]),
        encoding="utf-8",
    )

    lines = [
        "# Phase A — Baseline Execution Summary",
        "",
        f"- Images processed: {len(records)}",
        f"- Successful requests (no unhandled exception): {len(ok)}",
        f"- Execution errors: {len(err_rows)}",
        f"- API `status == 'success'`: {len(succ)}",
        f"- API `status == 'redo'`: {len(redo)}",
        f"- Non-null `extractedData.odometer`: {len(non_null_ext)}",
        f"- Null `extractedData.odometer`: {len(null_ext)}",
        f"- Mean latency: {mean_lat:.3f}s (max {max_lat:.3f}s)",
        "",
        "## Per-Image Baseline Outputs",
        "",
        "| Image | Status | Extracted | Candidate | Conf | Level | Pass | Latency(s) |",
        "|---|---|---:|---:|---:|---|---|---:|",
    ]
    for r in records:
        lvl = (((r.get("response") or {}).get("extractedData") or {}).get("odometer") or {}).get("level")
        if not lvl:
            cand = next((c for c in ((r.get("response") or {}).get("candidateParameters") or []) if c.get("field") == "odometer"), {})
            lvl = cand.get("level")
        lines.append(
            f"| {r['image']} | {r.get('status') or 'ERROR'} | {r.get('extracted_reading')} | "
            f"{r.get('candidate_reading')} | {r.get('final_confidence')} | {lvl} | "
            f"{r.get('pass_used')} | {r.get('wall_sec')} |"
        )
    SUMMARY_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main_cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Process at most N remaining images")
    parser.add_argument("--overwrite", action="store_true", help="Clear existing baseline_results.jsonl")
    args = parser.parse_args()

    if args.overwrite and JSONL_PATH.exists():
        JSONL_PATH.unlink()

    existing: Dict[str, Dict[str, Any]] = {}
    if JSONL_PATH.exists():
        for line in JSONL_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            existing[row["image"]] = row

    images = sorted(
        (p for p in IMAGES_DIR.iterdir() if p.is_file()),
        key=lambda p: p.name.lower(),
    )
    processed = 0
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        for p in images:
            if p.name in existing:
                continue
            rec = run_single(p)
            f.write(json.dumps(rec, default=_json_default) + "\n")
            f.flush()
            existing[p.name] = rec
            processed += 1
            print(
                f"[{len(existing)}/{len(images)}] {p.name}: status={rec['status']} "
                f"ext={rec['extracted_reading']} cand={rec['candidate_reading']} "
                f"conf={rec['final_confidence']} err={bool(rec['error'])}",
                flush=True,
            )
            if args.limit and processed >= args.limit:
                break

    ordered = [existing[p.name] for p in images if p.name in existing]
    write_reports(ordered)
    print(f"Saved {len(ordered)} records to {JSONL_PATH}", flush=True)


if __name__ == "__main__":
    main_cli()
