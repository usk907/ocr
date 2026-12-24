"""Comprehensive resumable batch evaluation over every image in a train folder.

Compares (without modifying any production code or model weights):
  1. RapidOCR direct (single pass + parse_odometer)
  2. Legacy /analyze equivalent (analysis.reliability.read_dashboard)
  3. V2 DashboardAnalyzer (/v2/analyze logic)
  4. YOLO display detector + cropped RapidOCR
  5. OpenOCR CTC recognizer on display crop (local eval only; approved=false in config)
  6. HTRNet experimental recognizer on cropped non-analog display regions only

Never fabricates ground truth from model predictions.
Saves incremental results after every image to results.jsonl + progress.json.
Generates CSVs, JSON summaries, and a standalone HTML dashboard in --output-dir.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import html
import io
import json
import os
import re
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.detector import DisplayDetector
from analysis.engine import RapidOCRAdapter
from analysis.model_runtime import create_rapidocr
from analysis.pipeline import DashboardAnalyzer
from analysis.recognition import OpenOCRRecognizer
from analysis.reliability import read_dashboard
from htr_inference import HTRRecognizer, crop_quad_line
from parsers.odometer import parse_odometer

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_DAY_GAMMA_LUT = np.array([((i / 255.0) ** 1.6) * 255 for i in range(256)], dtype=np.uint8)
_NIGHT_GAMMA_LUT = np.array([((i / 255.0) ** 0.58) * 255 for i in range(256)], dtype=np.uint8)


def _enhance_contrast_and_sharp(img: np.ndarray, clip_limit: float = 2.5) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    bgr = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(bgr, (0, 0), 2.0)
    return cv2.addWeighted(bgr, 1.45, blur, -0.45, 0)


def _enhance_adaptive(img: np.ndarray, lighting: str) -> np.ndarray:
    if lighting == "night":
        return _enhance_contrast_and_sharp(cv2.LUT(img, _NIGHT_GAMMA_LUT), clip_limit=3.0)
    return _enhance_contrast_and_sharp(cv2.LUT(img, _DAY_GAMMA_LUT), clip_limit=2.5)


def _detect_lighting(img: np.ndarray) -> str:
    return "night" if float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) < 75.0 else "day"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resize_for_ocr(img: np.ndarray, max_width: int = 960) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(1.0, max_width / float(w), (max_width * 2) / float(h))
    if scale < 1.0:
        sw = max_width if scale == max_width / float(w) else max(1, int(w * scale))
        return cv2.resize(img, (sw, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return img


def _edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(list(ref), list(hyp)) / float(len(ref))


def _norm_numeric_str(val: Any) -> Optional[str]:
    """Normalize numeric string without losing meaningful decimal digits (e.g. '15121.40' -> '15121.4')."""
    if val is None:
        return None
    s = str(val).strip().replace(",", "").replace(" ", "")
    if not s:
        return None
    if not re.fullmatch(r"\d+(?:\.\d+)?", s):
        return None
    if "." in s:
        ip, fp = s.split(".", 1)
        ip = ip.lstrip("0") or "0"
        fp = fp.rstrip("0")
        return f"{ip}.{fp}" if fp else ip
    return s.lstrip("0") or "0"


def _fmt_raw_reading(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _bbox_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    denom = area_a + area_b - inter
    return round(inter / denom, 4) if denom > 0 else 0.0


def _digits_only(s: Optional[str]) -> str:
    return re.sub(r"[^0-9]", "", s or "")


def _is_valid_numeric(val: str) -> bool:
    return bool(val) and bool(re.fullmatch(r"\d+(?:\.\d+)?", val.strip().replace(",", "")))


def load_existing_metadata(root: Path) -> Dict[str, Dict[str, Any]]:
    """Load verified OCR ground truth, approved geometry, and category hints keyed by SHA-256."""
    meta: Dict[str, Dict[str, Any]] = {}

    gt_rec_path = root / "benchmarks" / "phase_implementation_20261221" / "phase2_data" / "ground_truth_reconciled.json"
    if gt_rec_path.is_file():
        for rec in json.loads(gt_rec_path.read_text(encoding="utf-8")):
            sha = rec.get("sha256")
            if not sha:
                continue
            entry = meta.setdefault(sha, {})
            cat = rec.get("category_hint")
            if cat in ("mechanical", "digital"):
                entry["category"] = "analog_odometer" if cat == "mechanical" else "digital_odometer"
            elif cat:
                entry.setdefault("category", "unknown_odometer")
            if rec.get("status") == "verified_numeric" and rec.get("expected_reading") is not None:
                entry["gt_text"] = str(rec.get("raw_digits") or rec["expected_reading"]).strip()
                entry["gt_numeric"] = _norm_numeric_str(rec["expected_reading"])
                entry["gt_source"] = "ground_truth_reconciled.json"
            geom = rec.get("approved_geometry") or []
            if geom and isinstance(geom[0], dict) and len(geom[0].get("bbox") or []) == 4:
                entry["gt_bbox_xyxy"] = [float(v) for v in geom[0]["bbox"]]
                dt = geom[0].get("display_type")
                if dt in ("mechanical", "digital"):
                    entry["category"] = "analog_odometer" if dt == "mechanical" else "digital_odometer"

    v31_path = root / "benchmarks" / "additional_recovery_v1" / "verified_ground_truth.csv"
    if v31_path.is_file():
        with v31_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                sha = row.get("sha256", "").strip()
                if not sha:
                    continue
                entry = meta.setdefault(sha, {})
                dt = row.get("display_type", "").strip()
                if dt.startswith("digital"):
                    entry["category"] = "digital_odometer"
                elif dt.startswith("mechanical"):
                    entry["category"] = "analog_odometer"
                if row.get("verified", "").strip() == "True" and row.get("expected_text", "").strip():
                    # Prefer raw leading-zero preserving expected_text from visual verification
                    entry["gt_text"] = row["expected_text"].strip()
                    entry["gt_numeric"] = _norm_numeric_str(row.get("expected_numeric") or row["expected_text"])
                    entry["gt_source"] = "verified_ground_truth.csv"

    return meta


def discover_images(train_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]], List[Dict[str, Any]]]:
    """Recursively discover supported images in train_dir, deduplicating by SHA-256."""
    seen: Dict[str, str] = {}
    unique_items: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, str]] = []
    unsupported: List[Dict[str, Any]] = []

    for p in sorted(train_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            unsupported.append({"path": str(p), "reason": f"unsupported_ext:{p.suffix.lower()}"})
            continue
        sha = _sha256_file(p)
        if sha in seen:
            duplicates.append({"path": str(p), "duplicate_of": seen[sha], "sha256": sha})
            continue
        seen[sha] = str(p)
        unique_items.append({"path": p, "sha256": sha})
    return unique_items, duplicates, unsupported


def _eval_prediction(pred_str: str, gt_text: Optional[str], gt_num: Optional[str]) -> Dict[str, Any]:
    if gt_num is None or gt_text is None:
        return {"exact_match": "not_available", "cer": "", "missing_digits": "", "extra_digits": "", "invalid_numeric": False if _is_valid_numeric(pred_str) else bool(pred_str)}
    p_clean = pred_str.strip()
    p_num = _norm_numeric_str(p_clean)
    invalid = (not p_clean) or (p_num is None)
    exact = (p_num == gt_num) if p_num is not None else False
    # Compare CER against numeric canonical string (leading zero stripped when comparing numeric readings)
    cer_val = round(_cer(gt_num, p_num if p_num is not None else p_clean), 4)
    gt_d = _digits_only(gt_num)
    pr_d = _digits_only(p_num if p_num is not None else p_clean)
    missing = max(0, len(gt_d) - len(pr_d))
    extra = max(0, len(pr_d) - len(gt_d))
    return {
        "exact_match": exact,
        "cer": cer_val,
        "missing_digits": missing > 0,
        "extra_digits": extra > 0,
        "invalid_numeric": invalid,
    }


def _extract_v2_odo(v2_res: Dict[str, Any]) -> Tuple[str, Optional[float], str]:
    extracted = v2_res.get("extractedData") or v2_res.get("parameters") or {}
    cands = v2_res.get("candidateParameters") or []
    odo = extracted.get("odometer")
    if isinstance(odo, dict) and odo.get("value") is not None:
        val = str(odo.get("digits") or odo["value"])
        return val, odo.get("confidence"), "accepted"
    for c in cands:
        if c.get("field") == "odometer" and not c.get("suppressed") and c.get("value") is not None:
            val = str(c.get("digits") or c["value"])
            return val, c.get("confidence"), "candidate_only"
    return "", None, "none"


def _load_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("sha256"):
                    records[obj["sha256"]] = obj
            except Exception:
                continue
    return records


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _summarize_models(records: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    pipelines = ("rapidocr", "legacy", "v2", "yolo_crop_rapid", "openocr", "htrnet")
    summary_models: Dict[str, Any] = {}
    model_rows: List[Dict[str, Any]] = []

    def _calc(subset: List[Dict[str, Any]], pipe: str, scope: str) -> Dict[str, Any]:
        lat = [float(r[f"{pipe}_ms"]) for r in subset if isinstance(r.get(f"{pipe}_ms"), (int, float))]
        produced = sum(1 for r in subset if str(r.get(f"{pipe}_pred") or "").strip() != "")
        errors = sum(1 for r in subset if r.get(f"{pipe}_status") == "error")
        skipped = sum(1 for r in subset if str(r.get(f"{pipe}_status") or "").startswith("skipped"))

        gt_rows = [r for r in subset if r.get("gt_numeric")]
        # Only score exact/CER on rows where this engine actually ran (not intentionally skipped)
        eval_rows = [r for r in gt_rows if not str(r.get(f"{pipe}_status") or "").startswith("skipped")]
        exact_hits = sum(1 for r in eval_rows if r.get(f"{pipe}_exact") is True)
        cers = [float(r[f"{pipe}_cer"]) for r in eval_rows if isinstance(r.get(f"{pipe}_cer"), (int, float))]
        missing_cnt = sum(1 for r in eval_rows if r.get(f"{pipe}_missing_digits") is True)
        extra_cnt = sum(1 for r in eval_rows if r.get(f"{pipe}_extra_digits") is True)
        invalid_cnt = sum(1 for r in eval_rows if r.get(f"{pipe}_invalid_numeric") is True)
        n_eval = len(eval_rows)
        n_tot = len(subset)
        return {
            "scope": scope,
            "pipeline": pipe,
            "total_images": n_tot,
            "outputs_nonempty": produced,
            "output_rate": round(produced / n_tot, 4) if n_tot else 0.0,
            "skipped": skipped,
            "errors": errors,
            "gt_evaluated": n_eval,
            "exact_matches": exact_hits if n_eval else None,
            "exact_accuracy": round(exact_hits / n_eval, 4) if n_eval else "not_available",
            "cer": round(statistics.mean(cers), 4) if cers else "not_available",
            "missing_digit_rate": round(missing_cnt / n_eval, 4) if n_eval else "not_available",
            "extra_digit_rate": round(extra_cnt / n_eval, 4) if n_eval else "not_available",
            "invalid_numeric_rate": round(invalid_cnt / n_eval, 4) if n_eval else "not_available",
            "mean_ms": round(statistics.mean(lat), 2) if lat else 0.0,
            "median_ms": round(statistics.median(lat), 2) if lat else 0.0,
            "p95_ms": round(sorted(lat)[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))], 2) if lat else 0.0,
        }

    cats = ["all", "digital_odometer", "analog_odometer", "unknown_odometer"]
    for cat in cats:
        sub = records if cat == "all" else [r for r in records if r.get("category") == cat]
        if not sub:
            continue
        summary_models[cat] = {}
        for pipe in pipelines:
            m = _calc(sub, pipe, cat)
            summary_models[cat][pipe] = m
            model_rows.append(m)
    return summary_models, model_rows


def _build_html_report(
    out_path: Path,
    summary: Dict[str, Any],
    records: List[Dict[str, Any]],
    model_rows: List[Dict[str, Any]],
) -> None:
    def esc(v: Any) -> str:
        return html.escape(str("" if v is None else v))

    # Build model comparison rows
    comp_html = []
    for m in model_rows:
        acc_txt = (
            f"{m['exact_accuracy'] * 100:.1f}% ({m['exact_matches']}/{m['gt_evaluated']})"
            if isinstance(m["exact_accuracy"], float)
            else "not_available"
        )
        comp_html.append(
            f"<tr><td>{esc(m['scope'])}</td><td><b>{esc(m['pipeline'])}</b></td>"
            f"<td>{m['total_images']}</td><td>{m['outputs_nonempty']} ({m['output_rate']*100:.1f}%)</td>"
            f"<td>{m['skipped']}</td><td>{m['errors']}</td>"
            f"<td>{acc_txt}</td><td>{esc(m['cer'])}</td>"
            f"<td>{esc(m['missing_digit_rate'])}</td><td>{esc(m['extra_digit_rate'])}</td>"
            f"<td>{esc(m['invalid_numeric_rate'])}</td>"
            f"<td>{m['mean_ms']} / {m['median_ms']} / {m['p95_ms']}</td></tr>"
        )

    # Verified GT rows (show errors first!)
    gt_recs = sorted(
        [r for r in records if r.get("gt_numeric")],
        key=lambda r: (r.get("v2_exact") is True, r.get("filename", "")),
    )
    gt_html = []
    for r in gt_recs:
        img_uri = Path(r["abs_path"]).as_uri() if r.get("abs_path") else ""
        def cell_cls(k):
            v = r.get(f"{k}_exact")
            return "ok" if v is True else ("bad" if v is False else "na")
        gt_html.append(
            f"<tr><td><a href='{esc(img_uri)}'>{esc(r['filename'])}</a></td>"
            f"<td>{esc(r['category'])}</td>"
            f"<td><b>{esc(r['gt_text'])}</b></td>"
            f"<td class='{cell_cls('rapidocr')}'>{esc(r['rapidocr_pred'])}</td>"
            f"<td class='{cell_cls('legacy')}'>{esc(r['legacy_pred'])}</td>"
            f"<td class='{cell_cls('v2')}'>{esc(r['v2_pred'])}</td>"
            f"<td class='{cell_cls('yolo_crop_rapid')}'>{esc(r['yolo_crop_rapid_pred'])}</td>"
            f"<td class='{cell_cls('openocr')}'>{esc(r['openocr_pred'])}</td>"
            f"<td class='{cell_cls('htrnet')}'>{esc(r['htrnet_pred'])}</td>"
            f"<td>{esc(r['det_status'])}</td></tr>"
        )

    # Sample unlabeled rows (first 25 for quick browsing)
    unlabeled_html = []
    for r in [x for x in records if not x.get("gt_numeric")][:25]:
        unlabeled_html.append(
            f"<tr><td>{esc(r['filename'])}</td><td>{esc(r['category'])}</td>"
            f"<td><i>not_available</i></td><td>{esc(r['rapidocr_pred'])}</td>"
            f"<td>{esc(r['legacy_pred'])}</td><td>{esc(r['v2_pred'])}</td>"
            f"<td>{esc(r['yolo_crop_rapid_pred'])}</td><td>{esc(r['openocr_pred'])}</td>"
            f"<td>{esc(r['htrnet_pred'])}</td><td>{esc(r['det_status'])}</td></tr>"
        )

    det = summary["detection"]
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>Train Folder OCR Batch Report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:20px;background:#f7f8fa;color:#222}}
h1,h2{{margin-top:24px}}
.cards{{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}}
.card{{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px 16px;min-width:170px}}
.card .v{{font-size:22px;font-weight:700}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:12px;margin:10px 0}}
th,td{{border:1px solid #d5d8de;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#1f3a56;color:#fff;position:sticky;top:0}}
.ok{{background:#e6f6ea;color:#0a6328;font-weight:600}}
.bad{{background:#fdecea;color:#a12622;font-weight:600}}
.na{{background:#f1f3f5;color:#555}}
.note{{background:#fff8e1;border-left:4px solid #f0ad4e;padding:10px;margin:12px 0}}
</style>
</head>
<body>
<h1>Train Folder Multi-Pipeline OCR Evaluation</h1>
<div class="note">
<b>Train dir:</b> {esc(summary['train_dir'])} |
<b>Generated:</b> {esc(summary['generated_at'])} |
<b>HTRNet:</b> experimental, cropped non-analog displays only |
<b>OpenOCR:</b> local eval only (<code>approved: false</code> in configs/approved_models.json) |
Unlabeled images show <code>not_available</code> for accuracy (never scored against predictions).
</div>
<div class="cards">
  <div class="card"><div>Unique Images</div><div class="v">{summary['unique_images']}</div></div>
  <div class="card"><div>Processed</div><div class="v">{summary['processed_images']}</div></div>
  <div class="card"><div>Verified OCR GT</div><div class="v">{summary['verified_gt_count']} ({summary['gt_coverage_pct']}%)</div></div>
  <div class="card"><div>YOLO Localized</div><div class="v">{det['localized_success']} ({det['localization_success_rate']*100:.1f}%)</div></div>
  <div class="card"><div>Mean IoU (GT geom)</div><div class="v">{esc(det['mean_iou_vs_approved_geometry'])}</div></div>
  <div class="card"><div>Processing Errors</div><div class="v">{summary['processing_errors']}</div></div>
</div>
<h2>Model Comparison (All &amp; By Category)</h2>
<table>
<thead><tr><th>Scope</th><th>Pipeline</th><th>Images</th><th>Non-empty</th><th>Skipped</th><th>Errors</th><th>Exact Acc (GT)</th><th>CER (GT)</th><th>Miss Dig</th><th>Extra Dig</th><th>Invalid Num</th><th>Latency mean/med/p95 ms</th></tr></thead>
<tbody>{''.join(comp_html)}</tbody>
</table>
<h2>Verified Ground-Truth Predictions ({len(gt_recs)} images)</h2>
<table>
<thead><tr><th>Image</th><th>Category</th><th>GT (raw)</th><th>RapidOCR</th><th>Legacy</th><th>V2</th><th>YOLO+Crop</th><th>OpenOCR</th><th>HTRNet</th><th>Det Status</th></tr></thead>
<tbody>{''.join(gt_html)}</tbody>
</table>
<h2>Sample Unlabeled Predictions (first 25 of {summary['unique_images'] - len(gt_recs)})</h2>
<table>
<thead><tr><th>Image</th><th>Category</th><th>GT</th><th>RapidOCR</th><th>Legacy</th><th>V2</th><th>YOLO+Crop</th><th>OpenOCR</th><th>HTRNet</th><th>Det Status</th></tr></thead>
<tbody>{''.join(unlabeled_html)}</tbody>
</table>
</body></html>"""
    out_path.write_text(page, encoding="utf-8")


def write_reports(
    out_dir: Path,
    train_dir: Path,
    records_map: Dict[str, Dict[str, Any]],
    duplicates: List[Dict[str, str]],
    unsupported: List[Dict[str, Any]],
    errors: List[Dict[str, Any]],
) -> Dict[str, Any]:
    records = sorted(records_map.values(), key=lambda r: r["rel_path"])
    summary_models, model_rows = _summarize_models(records)

    det_ok = sum(1 for r in records if r.get("det_status") == "success")
    det_fail = sum(1 for r in records if r.get("det_status") != "success")
    ious = [float(r["det_iou"]) for r in records if isinstance(r.get("det_iou"), (int, float))]
    gt_count = sum(1 for r in records if r.get("gt_numeric"))
    bill_records = [r for r in records if r.get("category") in ("handwritten_bill", "printed_bill")]
    odo_records = [r for r in records if r not in bill_records]

    all_errors = list(errors)
    known_err_shas = {e.get("sha256") for e in all_errors if e.get("sha256")}
    for r in records:
        if r.get("processing_status") == "error" and r.get("sha256") not in known_err_shas:
            all_errors.append({"image": r.get("abs_path") or r.get("rel_path"), "sha256": r.get("sha256"), "error": r.get("error", "")})

    summary = {
        "train_dir": str(train_dir.resolve()),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "unique_images": len(records),
        "processed_images": sum(1 for r in records if r.get("processing_status") == "success"),
        "duplicate_files": len(duplicates),
        "unsupported_files": len(unsupported),
        "processing_errors": len(all_errors),
        "verified_gt_count": gt_count,
        "gt_coverage_pct": round(100.0 * gt_count / len(records), 2) if records else 0.0,
        "category_counts": dict(Counter(r.get("category", "unknown") for r in records)),
        "detection": {
            "localized_success": det_ok,
            "no_valid_crop": det_fail,
            "localization_success_rate": round(det_ok / len(records), 4) if records else 0.0,
            "no_crop_rate": round(det_fail / len(records), 4) if records else 0.0,
            "approved_geometry_evaluated": len(ious),
            "mean_iou_vs_approved_geometry": round(statistics.mean(ious), 4) if ious else "not_available",
        },
        "models": summary_models,
        "notes": {
            "bill_images_in_train_dir": len(bill_records),
            "openocr_license_note": "OpenOCR evaluated locally only; configs/approved_models.json marks approved=false.",
            "htrnet_note": "Experimental only; skipped on analog/mechanical dials and missing crops.",
        },
    }

    csv_fields = [
        "filename", "rel_path", "sha256", "category",
        "gt_text", "gt_numeric", "gt_source",
        "det_bbox_xyxy", "det_score", "det_status", "det_iou",
        "rapidocr_pred", "rapidocr_conf", "rapidocr_exact", "rapidocr_cer", "rapidocr_ms", "rapidocr_status",
        "legacy_pred", "legacy_conf", "legacy_exact", "legacy_cer", "legacy_ms", "legacy_status",
        "v2_pred", "v2_conf", "v2_mode", "v2_exact", "v2_cer", "v2_ms", "v2_status",
        "yolo_crop_rapid_pred", "yolo_crop_rapid_conf", "yolo_crop_rapid_exact", "yolo_crop_rapid_cer", "yolo_crop_rapid_ms", "yolo_crop_rapid_status",
        "openocr_pred", "openocr_conf", "openocr_exact", "openocr_cer", "openocr_ms", "openocr_status",
        "htrnet_pred", "htrnet_conf", "htrnet_exact", "htrnet_cer", "htrnet_ms", "htrnet_status",
        "total_ms", "processing_status", "error",
    ]
    _write_csv(out_dir / "all_predictions.csv", records, csv_fields)
    _write_csv(out_dir / "odometer_results.csv", odo_records, csv_fields)
    _write_csv(out_dir / "bill_results.csv", bill_records, csv_fields)
    _write_csv(
        out_dir / "model_comparison.csv",
        model_rows,
        [
            "scope", "pipeline", "total_images", "outputs_nonempty", "output_rate",
            "skipped", "errors", "gt_evaluated", "exact_matches", "exact_accuracy",
            "cer", "missing_digit_rate", "extra_digit_rate", "invalid_numeric_rate",
            "mean_ms", "median_ms", "p95_ms",
        ],
    )
    loc_fails = [r for r in records if r.get("det_status") != "success"]
    _write_csv(
        out_dir / "localization_failures.csv",
        loc_fails,
        ["filename", "rel_path", "sha256", "category", "gt_text", "det_status", "det_bbox_xyxy", "det_iou"],
    )
    rec_fails = [
        r for r in records
        if r.get("gt_numeric") and any(
            r.get(f"{p}_exact") is False
            for p in ("rapidocr", "legacy", "v2", "yolo_crop_rapid", "openocr", "htrnet")
        )
    ]
    _write_csv(out_dir / "recognition_failures.csv", rec_fails, csv_fields)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "processing_errors.json").write_text(
        json.dumps({"errors": all_errors, "duplicates": duplicates, "unsupported": unsupported}, indent=2),
        encoding="utf-8",
    )
    _build_html_report(out_dir / "report.html", summary, records, model_rows)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch test every image in train folder across all OCR pipelines")
    ap.add_argument("--train-dir", default=str(ROOT / "dataset" / "train" / "train"), help="Resolved train image folder")
    ap.add_argument("--output-dir", default=str(ROOT / "benchmarks" / "train_results"))
    ap.add_argument("--all-images", action="store_true", help="Process 100%% of discovered unique images")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing")
    ap.add_argument("--resume", action="store_true", help="Skip SHA-256 hashes already in results.jsonl")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--skip-legacy", action="store_true")
    ap.add_argument("--skip-v2", action="store_true")
    ap.add_argument("--skip-openocr", action="store_true")
    ap.add_argument("--skip-htr", action="store_true")
    args = ap.parse_args()

    train_dir = Path(args.train_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    print(f"Resolved train folder: {train_dir}", flush=True)
    items, duplicates, unsupported = discover_images(train_dir)
    print(f"Discovered unique={len(items)}, duplicates={len(duplicates)}, unsupported={len(unsupported)}", flush=True)

    meta_map = load_existing_metadata(ROOT)
    jsonl_path = out_dir / "results.jsonl"
    progress_path = out_dir / "progress.json"

    completed: Dict[str, Dict[str, Any]] = _load_jsonl(jsonl_path) if args.resume else {}
    if not args.resume and jsonl_path.exists():
        jsonl_path.unlink()
    if completed:
        print(f"Resume: {len(completed)} images already completed in {jsonl_path}", flush=True)

    # Initialize engines once (bounded CPU resources, zero weight edits)
    rapid = create_rapidocr()

    def run_ocr(img: np.ndarray) -> List[Dict[str, Any]]:
        res = rapid(img, use_cls=False)
        if not res or not res.txts:
            return []
        return [
            {"text": str(t), "confidence": round(float(s), 4), "box": b.tolist() if hasattr(b, "tolist") else list(b)}
            for b, t, s in zip(res.boxes, res.txts, res.scores)
        ]

    detector: Optional[DisplayDetector] = None
    det_path = ROOT / "runs" / "odo_detector" / "weights" / "best.onnx"
    if det_path.is_file():
        try:
            detector = DisplayDetector(det_path, threshold=0.35, output_format="raw_xywh", class_ids=(0,))
            print(f"Loaded YOLO detector: {det_path}", flush=True)
        except Exception as exc:
            print(f"YOLO detector unavailable: {exc}", flush=True)

    analyzer = DashboardAnalyzer(RapidOCRAdapter(run_ocr), _enhance_adaptive, detector)

    openocr: Optional[OpenOCRRecognizer] = None
    if not args.skip_openocr:
        om = ROOT / "experiments" / "specialized_ocr" / "openocr_rec_model.onnx"
        od = ROOT / "experiments" / "specialized_ocr" / "openocr_dict.txt"
        if om.is_file() and od.is_file():
            try:
                openocr = OpenOCRRecognizer(om, od)
                print(f"Loaded OpenOCR (local eval only, approved=false): {om}", flush=True)
            except Exception as exc:
                print(f"OpenOCR unavailable: {exc}", flush=True)

    htr: Optional[HTRRecognizer] = None
    if not args.skip_htr:
        hm = ROOT / "models" / "htrnet" / "best_model.pt"
        hc = ROOT / "models" / "htrnet" / "classes.npy"
        if hm.is_file() and hc.is_file():
            htr = HTRRecognizer(
                hm, hc, device="cpu", decoder="greedy",
                max_batch_size=max(1, min(args.batch_size, 4)),
                timeout_seconds=min(args.timeout, 10.0),
                num_threads=1,
            )
            print(f"HTRNet ready (lazy load): {hm} | ok={htr.load()}", flush=True)

    target_items = items if (args.all_images or args.limit <= 0) else items[: args.limit]
    if args.limit > 0:
        target_items = items[: args.limit]

    errors: List[Dict[str, Any]] = []
    run_start = time.perf_counter()
    new_count = 0

    with jsonl_path.open("a", encoding="utf-8") as jfh:
        for idx, item in enumerate(target_items, 1):
            sha = item["sha256"]
            path: Path = item["path"]
            if sha in completed:
                continue

            img_t0 = time.perf_counter()
            info = meta_map.get(sha, {})
            rel_path = str(path.relative_to(ROOT)).replace("\\", "/") if path.is_relative_to(ROOT) else str(path)
            rec: Dict[str, Any] = {
                "filename": path.name,
                "rel_path": rel_path,
                "abs_path": str(path),
                "sha256": sha,
                "category": info.get("category", "unknown_odometer"),
                "gt_text": info.get("gt_text", ""),
                "gt_numeric": info.get("gt_numeric", ""),
                "gt_source": info.get("gt_source", ""),
                "det_bbox_xyxy": "",
                "det_score": "",
                "det_status": "not_run",
                "det_iou": "",
                "v2_mode": "",
                "processing_status": "success",
                "error": "",
            }
            for p in ("rapidocr", "legacy", "v2", "yolo_crop_rapid", "openocr", "htrnet"):
                rec[f"{p}_pred"] = ""
                rec[f"{p}_conf"] = ""
                rec[f"{p}_exact"] = "not_available"
                rec[f"{p}_cer"] = ""
                rec[f"{p}_missing_digits"] = ""
                rec[f"{p}_extra_digits"] = ""
                rec[f"{p}_invalid_numeric"] = ""
                rec[f"{p}_ms"] = 0.0
                rec[f"{p}_status"] = "skipped"

            try:
                img_full = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img_full is None or img_full.size == 0:
                    raise ValueError("Unreadable image")
                img_960 = _resize_for_ocr(img_full, 960)
                lighting = _detect_lighting(img_960)
                h_f, w_f = img_full.shape[:2]

                # 1. RapidOCR direct (single pass)
                t0 = time.perf_counter()
                try:
                    dets = run_ocr(img_960)
                    parsed = parse_odometer(dets, image=img_960)
                    odo = parsed.get("odometer") if isinstance(parsed, dict) else None
                    pred = _fmt_raw_reading(odo.get("rawText") or odo.get("value")) if isinstance(odo, dict) and odo.get("value") is not None else ""
                    rec["rapidocr_pred"] = pred
                    rec["rapidocr_conf"] = odo.get("confidence", "") if isinstance(odo, dict) else ""
                    rec["rapidocr_status"] = "ok"
                except Exception as exc:
                    rec["rapidocr_status"] = "error"
                    rec["error"] += f"rapidocr:{type(exc).__name__}; "
                rec["rapidocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

                # 2. Legacy /analyze equivalent (read_dashboard)
                if not args.skip_legacy:
                    t0 = time.perf_counter()
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            _ldets, lext, _lpass = read_dashboard(
                                img_960, run_ocr, _enhance_adaptive, lighting, rapid.recognize_txt, img_full
                            )
                        lodo = lext.get("odometer") if isinstance(lext, dict) else None
                        pred = _fmt_raw_reading(lodo.get("rawText") or lodo.get("value")) if isinstance(lodo, dict) and lodo.get("value") is not None else ""
                        rec["legacy_pred"] = pred
                        rec["legacy_conf"] = lodo.get("confidence", "") if isinstance(lodo, dict) else ""
                        rec["legacy_status"] = "ok"
                    except Exception as exc:
                        rec["legacy_status"] = "error"
                        rec["error"] += f"legacy:{type(exc).__name__}; "
                    rec["legacy_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

                # 3. V2 DashboardAnalyzer
                if not args.skip_v2:
                    t0 = time.perf_counter()
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            v2_res = analyzer.analyze(img_full)
                        v_pred, v_conf, v_mode = _extract_v2_odo(v2_res)
                        rec["v2_pred"] = v_pred
                        rec["v2_conf"] = "" if v_conf is None else v_conf
                        rec["v2_mode"] = v_mode
                        rec["v2_status"] = "ok"
                    except Exception as exc:
                        rec["v2_status"] = "error"
                        rec["error"] += f"v2:{type(exc).__name__}; "
                    rec["v2_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

                # 4. YOLO display detector + cropped RapidOCR
                det_crop: Optional[np.ndarray] = None
                if detector is not None:
                    try:
                        regions = detector.detect(img_full)
                    except Exception as exc:
                        regions = []
                        rec["det_status"] = f"error:{type(exc).__name__}"
                    if regions:
                        bx, by, bw, bh = regions[0]["box"]
                        xyxy = [bx, by, bx + bw, by + bh]
                        rec["det_bbox_xyxy"] = json.dumps(xyxy)
                        rec["det_score"] = round(float(regions[0]["score"]), 4)
                        rec["det_status"] = "success"
                        if info.get("gt_bbox_xyxy"):
                            rec["det_iou"] = _bbox_iou_xyxy(xyxy, info["gt_bbox_xyxy"])
                        px, py = round(bw * 0.14), round(bh * 0.25)
                        x1, y1 = max(0, bx - px), max(0, by - py)
                        x2, y2 = min(w_f, bx + bw + px), min(h_f, by + bh + py)
                        if x2 > x1 and y2 > y1:
                            det_crop = img_full[y1:y2, x1:x2]
                    elif rec["det_status"] == "not_run":
                        rec["det_status"] = "no_detection"

                if det_crop is not None and det_crop.size > 0:
                    t0 = time.perf_counter()
                    try:
                        cdets = run_ocr(det_crop)
                        cparsed = parse_odometer(cdets, image=det_crop)
                        codo = cparsed.get("odometer") if isinstance(cparsed, dict) else None
                        pred = _fmt_raw_reading(codo.get("rawText") or codo.get("value")) if isinstance(codo, dict) and codo.get("value") is not None else ""
                        rec["yolo_crop_rapid_pred"] = pred
                        rec["yolo_crop_rapid_conf"] = codo.get("confidence", "") if isinstance(codo, dict) else ""
                        rec["yolo_crop_rapid_status"] = "ok"
                    except Exception as exc:
                        rec["yolo_crop_rapid_status"] = "error"
                        rec["error"] += f"yolo_crop:{type(exc).__name__}; "
                    rec["yolo_crop_rapid_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                else:
                    rec["yolo_crop_rapid_status"] = "skipped_no_crop"

                # 5. OpenOCR on display crop (local eval only)
                if openocr is not None and det_crop is not None and det_crop.size > 0:
                    t0 = time.perf_counter()
                    try:
                        o_res = openocr.recognize([det_crop])[0]
                        rec["openocr_pred"] = str((o_res or {}).get("text") or "").strip()
                        rec["openocr_conf"] = round(float((o_res or {}).get("confidence") or 0.0), 4)
                        rec["openocr_status"] = "ok"
                    except Exception as exc:
                        rec["openocr_status"] = "error"
                        rec["error"] += f"openocr:{type(exc).__name__}; "
                    rec["openocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                elif openocr is not None:
                    rec["openocr_status"] = "skipped_no_crop"

                # 6. HTRNet experimental (non-analog cropped display regions only)
                if htr is not None:
                    if rec["category"] == "analog_odometer":
                        rec["htrnet_status"] = "skipped_analog_dial"
                    elif det_crop is None or det_crop.size == 0:
                        rec["htrnet_status"] = "skipped_no_crop"
                    else:
                        t0 = time.perf_counter()
                        h_res = htr.recognize(det_crop)
                        rec["htrnet_pred"] = str(h_res.get("text") or "").strip()
                        rec["htrnet_conf"] = h_res.get("confidence", 0.0)
                        rec["htrnet_status"] = "error" if h_res.get("error") else "ok"
                        rec["htrnet_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                        if h_res.get("error"):
                            rec["error"] += f"htr:{h_res['error']}; "

                # Score against verified GT only
                gt_t = info.get("gt_text")
                gt_n = info.get("gt_numeric")
                for p in ("rapidocr", "legacy", "v2", "yolo_crop_rapid", "openocr", "htrnet"):
                    ev = _eval_prediction(rec[f"{p}_pred"], gt_t, gt_n)
                    rec[f"{p}_exact"] = ev["exact_match"]
                    rec[f"{p}_cer"] = ev["cer"]
                    rec[f"{p}_missing_digits"] = ev["missing_digits"]
                    rec[f"{p}_extra_digits"] = ev["extra_digits"]
                    rec[f"{p}_invalid_numeric"] = ev["invalid_numeric"]

            except Exception as exc:
                rec["processing_status"] = "error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                errors.append({"image": str(path), "sha256": sha, "error": rec["error"], "trace": traceback.format_exc()[-600:]})

            rec["total_ms"] = round((time.perf_counter() - img_t0) * 1000.0, 2)
            jfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jfh.flush()
            completed[sha] = rec
            new_count += 1

            elapsed = time.perf_counter() - run_start
            avg = elapsed / new_count
            rem = (len(target_items) - idx) * avg
            if idx % 10 == 0 or idx == 1 or idx == len(target_items):
                print(
                    f"[{idx}/{len(target_items)}] {path.name} ({rec['category']}) "
                    f"det={rec['det_status']} rapid={rec['rapidocr_pred']!r} leg={rec['legacy_pred']!r} "
                    f"v2={rec['v2_pred']!r} open={rec['openocr_pred']!r} htr={rec['htrnet_pred']!r} "
                    f"{rec['total_ms']:.0f}ms | avg={avg:.2f}s ETA={rem/60:.1f}m",
                    flush=True,
                )
            if new_count % 10 == 0:
                progress_path.write_text(
                    json.dumps({
                        "completed": len(completed),
                        "total_target": len(target_items),
                        "new_this_run": new_count,
                        "errors": len(errors),
                        "elapsed_sec": round(elapsed, 1),
                        "avg_sec_per_img": round(avg, 2),
                    }, indent=2),
                    encoding="utf-8",
                )
                gc.collect()

    summary = write_reports(out_dir, train_dir, completed, duplicates, unsupported, errors)
    progress_path.write_text(
        json.dumps({
            "completed": len(completed),
            "total_target": len(target_items),
            "new_this_run": new_count,
            "errors": len(errors),
            "done": len(completed) >= len(target_items),
            "elapsed_sec": round(time.perf_counter() - run_start, 1),
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({k: summary[k] for k in ("unique_images", "processed_images", "verified_gt_count", "gt_coverage_pct", "processing_errors", "detection")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
