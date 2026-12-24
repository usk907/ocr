"""Standalone RapidOCR vs HTRNet benchmark runner.

Distinguishes:
  - Line-crop ground truth (`crop_ground_truth` or `ground_truth.text`) -> CER, WER, exact-line.
  - Whole-document ground truth (`ground_truth.invoice_number`, `total_amount`, `odometer`, etc.)
    -> requires detection + recognition + parsing + extraction stages.

Never fabricates metrics when HTRNet weights or classes.npy are unavailable.
Outputs into benchmarks/results/:
  - bill_comparison.csv
  - odometer_comparison.csv
  - summary.json
  - failed_cases.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bill_parser import extract_bill_data
from htr_inference import HTRRecognizer, crop_quad_line, select_handwriting_candidates
from parsers.odometer import parse_odometer

BILL_TYPES = ("handwritten_bill", "printed_bill")
ODO_TYPES = ("digital_odometer", "analog_odometer")


def _process_rss_mb() -> Optional[float]:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            handle_fn = ctypes.windll.kernel32.GetCurrentProcess
            handle_fn.restype = wintypes.HANDLE
            pmi_fn = ctypes.windll.psapi.GetProcessMemoryInfo
            pmi_fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            pmi_fn.restype = wintypes.BOOL
            if pmi_fn(handle_fn(), ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            rss_pages = int(statm.read_text(encoding="utf-8").split()[1])
            return round(rss_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    return None


def _edit_distance(a: List[Any], b: List[Any]) -> int:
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


def compute_cer(ref: str, hyp: str) -> float:
    r = list(ref)
    if not r:
        return 0.0 if not hyp else 1.0
    return _edit_distance(r, list(hyp)) / float(len(r))


def compute_wer(ref: str, hyp: str) -> float:
    r = ref.split()
    h = hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    return _edit_distance(r, h) / float(len(r))


def _norm_num(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    if not s:
        return None
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else f"{f:.2f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


def _latency_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    s = sorted(values)
    p95_idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return {
        "count": len(s),
        "mean_ms": round(statistics.mean(s), 2),
        "median_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[p95_idx], 2),
        "max_ms": round(s[-1], 2),
    }


def _load_rapidocr():
    from analysis.model_runtime import create_rapidocr
    return create_rapidocr()


def _rapid_detect_lines(engine: Any, image) -> List[Dict[str, Any]]:
    res = engine(image, use_cls=False)
    if not res or not res.txts:
        return []
    lines = []
    for box, txt, sc in zip(res.boxes, res.txts, res.scores):
        lines.append({
            "text": str(txt),
            "confidence": round(float(sc), 4),
            "box": box.tolist() if hasattr(box, "tolist") else list(box),
        })
    return lines


def _summarize_group(rows: List[Dict[str, Any]], kind: str) -> Dict[str, Any]:
    rapid_lat = [r["rapid_ms"] for r in rows if r.get("rapid_ms") is not None]
    htr_lat = [r["htr_ms"] for r in rows if r.get("htr_ms") is not None]
    cers_r = [r["rapid_cer"] for r in rows if r.get("rapid_cer") is not None]
    cers_h = [r["htr_cer"] for r in rows if r.get("htr_cer") is not None]
    wers_r = [r["rapid_wer"] for r in rows if r.get("rapid_wer") is not None]
    wers_h = [r["htr_wer"] for r in rows if r.get("htr_wer") is not None]
    exact_r = [r["rapid_exact_line"] for r in rows if r.get("rapid_exact_line") is not None]
    exact_h = [r["htr_exact_line"] for r in rows if r.get("htr_exact_line") is not None]
    timeouts = sum(1 for r in rows if r.get("htr_error") == "timeout")
    skipped = sum(1 for r in rows if str(r.get("htr_error") or "").startswith("skipped_"))
    failures = sum(1 for r in rows if r.get("htr_error") and r.get("htr_error") != "timeout" and not str(r.get("htr_error") or "").startswith("skipped_"))

    out: Dict[str, Any] = {
        "samples": len(rows),
        "rapid_latency": _latency_stats(rapid_lat),
        "htr_latency": _latency_stats(htr_lat),
        "htr_skipped_count": skipped,
        "htr_timeout_rate": round(timeouts / len(rows), 4) if rows else 0.0,
        "htr_failure_rate": round(failures / len(rows), 4) if rows else 0.0,
        "rapid_cer": round(statistics.mean(cers_r), 4) if cers_r else None,
        "htr_cer": round(statistics.mean(cers_h), 4) if cers_h else None,
        "rapid_wer": round(statistics.mean(wers_r), 4) if wers_r else None,
        "htr_wer": round(statistics.mean(wers_h), 4) if wers_h else None,
        "rapid_exact_line_acc": round(sum(exact_r) / len(exact_r), 4) if exact_r else None,
        "htr_exact_line_acc": round(sum(exact_h) / len(exact_h), 4) if exact_h else None,
    }
    if kind in BILL_TYPES:
        def _acc(col: str):
            vals = [r[col] for r in rows if r.get(col) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None
        out.update({
            "rapid_exact_amount_acc": _acc("rapid_exact_amount"),
            "htr_exact_amount_acc": _acc("htr_exact_amount"),
            "rapid_exact_invoice_no_acc": _acc("rapid_exact_invoice_no"),
            "htr_exact_invoice_no_acc": _acc("htr_exact_invoice_no"),
            "rapid_exact_date_acc": _acc("rapid_exact_date"),
            "htr_exact_date_acc": _acc("htr_exact_date"),
            "rapid_exact_vendor_acc": _acc("rapid_exact_vendor"),
            "htr_exact_vendor_acc": _acc("htr_exact_vendor"),
            "rapid_exact_subtotal_acc": _acc("rapid_exact_subtotal"),
            "htr_exact_subtotal_acc": _acc("htr_exact_subtotal"),
            "rapid_exact_tax_acc": _acc("rapid_exact_tax"),
            "htr_exact_tax_acc": _acc("htr_exact_tax"),
            "rapid_field_acc_overall": _acc("rapid_field_acc"),
            "htr_field_acc_overall": _acc("htr_field_acc"),
        })
        field_cer_r = [r["rapid_field_cer"] for r in rows if r.get("rapid_field_cer") is not None]
        field_cer_h = [r["htr_field_cer"] for r in rows if r.get("htr_field_cer") is not None]
        field_wer_r = [r["rapid_field_wer"] for r in rows if r.get("rapid_field_wer") is not None]
        field_wer_h = [r["htr_field_wer"] for r in rows if r.get("htr_field_wer") is not None]
        out.update({
            "rapid_field_cer": round(statistics.mean(field_cer_r), 4) if field_cer_r else None,
            "htr_field_cer": round(statistics.mean(field_cer_h), 4) if field_cer_h else None,
            "rapid_field_wer": round(statistics.mean(field_wer_r), 4) if field_wer_r else None,
            "htr_field_wer": round(statistics.mean(field_wer_h), 4) if field_wer_h else None,
        })
        item_r = [r["rapid_item_amt_acc"] for r in rows if r.get("rapid_item_amt_acc") is not None]
        item_h = [r["htr_item_amt_acc"] for r in rows if r.get("htr_item_amt_acc") is not None]
        out.update({
            "rapid_item_amt_acc": round(sum(item_r) / len(item_r), 4) if item_r else None,
            "htr_item_amt_acc": round(sum(item_h) / len(item_h), 4) if item_h else None,
        })
    if kind in ODO_TYPES:
        odo_r = [r["rapid_exact_odometer"] for r in rows if r.get("rapid_exact_odometer") is not None]
        odo_h = [r["htr_exact_odometer"] for r in rows if r.get("htr_exact_odometer") is not None]
        out.update({
            "rapid_exact_odometer_acc": round(sum(odo_r) / len(odo_r), 4) if odo_r else None,
            "htr_exact_odometer_acc": round(sum(odo_h) / len(odo_h), 4) if odo_h else None,
        })
    return out


def _compare_bill_fields(parsed: Dict[str, Any], gt: Dict[str, Any]) -> Dict[str, Any]:
    def _eq_str(a: Any, b: Any) -> Optional[bool]:
        if b is None or str(b).strip() == "":
            return None
        return str(a or "").strip().casefold() == str(b).strip().casefold()

    def _eq_num(a: Any, b: Any) -> Optional[bool]:
        nb = _norm_num(b)
        if nb is None:
            return None
        return _norm_num(a) == nb

    checks = {
        "exact_vendor": _eq_str(parsed.get("vendor_name"), gt.get("vendor_name")),
        "exact_invoice_no": _eq_str(parsed.get("invoice_number"), gt.get("invoice_number")),
        "exact_date": _eq_str(parsed.get("invoice_date"), gt.get("invoice_date")),
        "exact_subtotal": _eq_num(parsed.get("subtotal"), gt.get("subtotal")),
        "exact_tax": _eq_num(parsed.get("tax_amount"), gt.get("tax_amount")),
        "exact_amount": _eq_num(parsed.get("total_amount"), gt.get("total_amount")),
    }
    scored = [v for v in checks.values() if v is not None]
    field_acc = round(sum(scored) / len(scored), 4) if scored else None

    # Field-level CER/WER over expected scalar GT values (never treats OCR as GT)
    cers, wers = [], []
    for k_gt, k_p, is_num in (
        ("vendor_name", "vendor_name", False),
        ("invoice_number", "invoice_number", False),
        ("invoice_date", "invoice_date", False),
        ("subtotal", "subtotal", True),
        ("tax_amount", "tax_amount", True),
        ("total_amount", "total_amount", True),
    ):
        gv = gt.get(k_gt)
        if gv is None or str(gv).strip() == "":
            continue
        ref = (_norm_num(gv) or "") if is_num else str(gv).strip()
        hyp = (_norm_num(parsed.get(k_p)) or "") if is_num else str(parsed.get(k_p) or "").strip()
        cers.append(compute_cer(ref, hyp))
        wers.append(compute_wer(ref, hyp))

    # Item-amount recall/accuracy (fraction of GT item amounts extracted accurately)
    gt_items = gt.get("items") or []
    item_amt_acc = None
    if gt_items:
        p_amts = [_norm_num(it.get("amount")) for it in (parsed.get("items") or []) if _norm_num(it.get("amount")) is not None]
        remaining = list(p_amts)
        hits = 0
        for it in gt_items:
            want = _norm_num(it.get("amount"))
            if want in remaining:
                remaining.remove(want)
                hits += 1
        item_amt_acc = round(hits / len(gt_items), 4)

    return {
        **checks,
        "field_acc": field_acc,
        "field_cer": round(statistics.mean(cers), 4) if cers else None,
        "field_wer": round(statistics.mean(wers), 4) if wers else None,
        "item_amt_acc": item_amt_acc,
    }


def run_benchmark(
    manifest_path: Path,
    output_dir: Path,
    *,
    model_path: str,
    classes_path: str,
    decoder: str = "greedy",
    timeout_seconds: float = 10.0,
    max_batch_size: int = 2,
    max_bill_regions: int = 60,
    save_crops_dir: Optional[Path] = None,
    rapid_engine: Any = None,
    htr_recognizer: Optional[HTRRecognizer] = None,
) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples") or []
    base_dir = manifest_path.parent

    rss_start = _process_rss_mb()
    tracemalloc.start()

    rapid = rapid_engine or _load_rapidocr()
    htr = htr_recognizer or HTRRecognizer(
        model_path=model_path,
        classes_path=classes_path,
        decoder=decoder,
        max_batch_size=max_batch_size,
        timeout_seconds=timeout_seconds,
    )
    htr_ready = htr.load()
    htr_status = "loaded" if htr_ready else f"unavailable: {htr.load_error}"
    rss_after_load = _process_rss_mb()

    bill_rows: List[Dict[str, Any]] = []
    line_crop_rows: List[Dict[str, Any]] = []
    odo_rows: List[Dict[str, Any]] = []
    failed_cases: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if save_crops_dir is not None:
        save_crops_dir.mkdir(parents=True, exist_ok=True)

    for sample in samples:
        sid = sample.get("id", "")
        stype = sample.get("type", "unknown")
        img_rel = sample.get("image", "")
        img_path = (base_dir / img_rel) if not Path(img_rel).is_absolute() else Path(img_rel)
        gt = sample.get("ground_truth") or {}
        is_line_crop = bool(sample.get("is_line_crop")) or ("text" in gt and len(gt) == 1)

        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            failed_cases.append({"id": sid, "type": stype, "image": str(img_path), "error": "image_unreadable"})
            continue

        t0 = time.perf_counter()
        rapid_lines = _rapid_detect_lines(rapid, image)
        rapid_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if stype in BILL_TYPES:
            rapid_page = {"page_number": 1, "processing_method": "ocr", "raw_text": "\n".join(l["text"] for l in rapid_lines), "ocr_lines": rapid_lines}
            rapid_data, _ = extract_bill_data([rapid_page])

            htr_lines: List[Dict[str, Any]] = []
            htr_ms: Optional[float] = None
            htr_err: Optional[str] = None
            htr_text_joined = ""
            crop_count = 0
            if is_line_crop:
                t1 = time.perf_counter()
                pred = htr.recognize(image, timeout_seconds=timeout_seconds)
                htr_ms = round((time.perf_counter() - t1) * 1000.0, 2)
                htr_err = pred.get("error")
                htr_text_joined = pred.get("text", "")
                htr_data = {}
                crop_count = 1
            else:
                # For apples-to-apples bill benchmark, evaluate ALL detected text-line crops
                # (bounded by max_bill_regions); NEVER feed full invoice image into HTRNet.
                candidates = select_handwriting_candidates(
                    rapid_lines,
                    image.shape,
                    bill_type="written",
                    max_regions=max_bill_regions,
                )
                cand_ids = {id(c) for c in candidates}
                crops = []
                crop_indices = []
                for idx, line in enumerate(rapid_lines):
                    htr_lines.append(dict(line))
                    if id(line) in cand_ids:
                        c = crop_quad_line(image, line.get("box") or [])
                        if c is not None:
                            crops.append(c)
                            crop_indices.append(idx)
                            if save_crops_dir is not None and len(crops) <= 5:
                                cv2.imwrite(str(save_crops_dir / f"{sid}_line_{idx:02d}.png"), c)
                crop_count = len(crops)
                # Ensure per-bill timeout allows cropped batch work in offline benchmark.
                bill_budget = max(timeout_seconds, 60.0)
                t1 = time.perf_counter()
                preds = htr.recognize_batch(crops, timeout_seconds=bill_budget) if crops else []
                htr_ms = round((time.perf_counter() - t1) * 1000.0, 2)
                for idx, crop_arr, pred in zip(crop_indices, crops, preds):
                    rapid_ln_txt = rapid_lines[idx]["text"]
                    htr_ln_txt = pred.get("text", "") if pred.get("error") is None else ""
                    if pred.get("error") is None:
                        htr_lines[idx]["text"] = htr_ln_txt
                    else:
                        htr_err = pred["error"]
                    line_crop_rows.append({
                        "id": sid,
                        "type": stype,
                        "line_idx": idx,
                        "crop_w": int(crop_arr.shape[1]),
                        "crop_h": int(crop_arr.shape[0]),
                        "rapid_text": rapid_ln_txt,
                        "rapid_conf": rapid_lines[idx]["confidence"],
                        "htr_text": htr_ln_txt,
                        "htr_conf": pred.get("confidence", 0.0),
                        "htr_ms": pred.get("elapsed_ms", 0.0),
                        "htr_error": pred.get("error") or "",
                        "exact_agree": rapid_ln_txt.strip() == htr_ln_txt.strip(),
                    })
                htr_text_joined = "\n".join(l["text"] for l in htr_lines)
                htr_page = {"page_number": 1, "processing_method": "ocr", "raw_text": htr_text_joined, "ocr_lines": htr_lines}
                htr_data, _ = extract_bill_data([htr_page])

            gt_text = gt.get("text")
            rapid_text = " ".join(l["text"] for l in rapid_lines) if is_line_crop else rapid_page["raw_text"]
            rf = _compare_bill_fields(rapid_data, gt) if not is_line_crop else {}
            hf = _compare_bill_fields(htr_data, gt) if (not is_line_crop and htr_ready and not htr_err) else {}

            row: Dict[str, Any] = {
                "id": sid,
                "type": stype,
                "subtype": sample.get("subtype", ""),
                "level": "line_crop" if is_line_crop else "document",
                "crop_count": crop_count,
                "rapid_text": rapid_text,
                "htr_text": htr_text_joined if htr_ready else "",
                "gt_text": gt_text or "",
                "rapid_cer": round(compute_cer(gt_text, rapid_text), 4) if gt_text is not None else None,
                "htr_cer": round(compute_cer(gt_text, htr_text_joined), 4) if (gt_text is not None and htr_ready and not htr_err) else None,
                "rapid_wer": round(compute_wer(gt_text, rapid_text), 4) if gt_text is not None else None,
                "htr_wer": round(compute_wer(gt_text, htr_text_joined), 4) if (gt_text is not None and htr_ready and not htr_err) else None,
                "rapid_exact_line": (rapid_text.strip() == gt_text.strip()) if gt_text is not None else None,
                "htr_exact_line": (htr_text_joined.strip() == gt_text.strip()) if (gt_text is not None and htr_ready and not htr_err) else None,
                "rapid_vendor": rapid_data.get("vendor_name") or "",
                "htr_vendor": (htr_data.get("vendor_name") or "") if htr_ready else "",
                "rapid_invoice_no": rapid_data.get("invoice_number") or "",
                "htr_invoice_no": (htr_data.get("invoice_number") or "") if htr_ready else "",
                "rapid_date": rapid_data.get("invoice_date") or "",
                "htr_date": (htr_data.get("invoice_date") or "") if htr_ready else "",
                "rapid_total": _norm_num(rapid_data.get("total_amount")) or "",
                "htr_total": (_norm_num(htr_data.get("total_amount")) or "") if htr_ready else "",
                "rapid_exact_vendor": rf.get("exact_vendor"),
                "htr_exact_vendor": hf.get("exact_vendor"),
                "rapid_exact_invoice_no": rf.get("exact_invoice_no"),
                "htr_exact_invoice_no": hf.get("exact_invoice_no"),
                "rapid_exact_date": rf.get("exact_date"),
                "htr_exact_date": hf.get("exact_date"),
                "rapid_exact_subtotal": rf.get("exact_subtotal"),
                "htr_exact_subtotal": hf.get("exact_subtotal"),
                "rapid_exact_tax": rf.get("exact_tax"),
                "htr_exact_tax": hf.get("exact_tax"),
                "rapid_exact_amount": rf.get("exact_amount"),
                "htr_exact_amount": hf.get("exact_amount"),
                "rapid_field_acc": rf.get("field_acc"),
                "htr_field_acc": hf.get("field_acc"),
                "rapid_field_cer": rf.get("field_cer"),
                "htr_field_cer": hf.get("field_cer"),
                "rapid_field_wer": rf.get("field_wer"),
                "htr_field_wer": hf.get("field_wer"),
                "rapid_item_amt_acc": rf.get("item_amt_acc"),
                "htr_item_amt_acc": hf.get("item_amt_acc"),
                "rapid_ms": rapid_ms,
                "htr_ms": htr_ms if htr_ready else None,
                "htr_error": htr_err if htr_ready else htr_status,
            }
            bill_rows.append(row)
            grouped[stype].append(row)
            if (row["rapid_exact_amount"] is False) or (row["htr_exact_amount"] is False) or htr_err:
                failed_cases.append(row)

        elif stype in ODO_TYPES:
            evidence: Dict[str, Any] = {}
            rapid_parsed = parse_odometer(rapid_lines, image=image, evidence=evidence)
            rapid_odo = (rapid_parsed.get("odometer") or {}).get("value")
            crop = image
            if not is_line_crop and (evidence.get("pick") or {}).get("box"):
                extracted_crop = crop_quad_line(image, evidence["pick"]["box"])
                if extracted_crop is not None:
                    crop = extracted_crop

            htr_text = ""
            htr_odo = None
            htr_ms = None
            htr_err = None
            if stype == "analog_odometer":
                htr_err = "skipped_analog_odometer_handwriting_model"
            else:
                t1 = time.perf_counter()
                pred = htr.recognize(crop, timeout_seconds=timeout_seconds)
                htr_ms = round((time.perf_counter() - t1) * 1000.0, 2)
                htr_err = pred.get("error")
                htr_text = pred.get("text", "")
                if htr_ready and not htr_err:
                    h_parsed = parse_odometer([{"text": htr_text, "confidence": pred.get("confidence", 0.0), "box": [[0, 0], [crop.shape[1], 0], [crop.shape[1], crop.shape[0]], [0, crop.shape[0]]]}], image=crop)
                    htr_odo = (h_parsed.get("odometer") or {}).get("value")

            gt_odo = _norm_num(gt.get("odometer"))
            gt_text = gt.get("text")
            rapid_text = " ".join(l["text"] for l in rapid_lines)

            row = {
                "id": sid,
                "type": stype,
                "level": "line_crop" if is_line_crop else "display_image",
                "gt_odometer": gt_odo or "",
                "rapid_odometer": _norm_num(rapid_odo) or "",
                "htr_odometer": _norm_num(htr_odo) or "",
                "rapid_text": rapid_text,
                "htr_text": htr_text if htr_ready else "",
                "rapid_cer": round(compute_cer(gt_text, rapid_text), 4) if gt_text is not None else None,
                "htr_cer": round(compute_cer(gt_text, htr_text), 4) if (gt_text is not None and htr_ready and not htr_err) else None,
                "rapid_wer": round(compute_wer(gt_text, rapid_text), 4) if gt_text is not None else None,
                "htr_wer": round(compute_wer(gt_text, htr_text), 4) if (gt_text is not None and htr_ready and not htr_err) else None,
                "rapid_exact_line": (rapid_text.strip() == gt_text.strip()) if gt_text is not None else None,
                "htr_exact_line": (htr_text.strip() == gt_text.strip()) if (gt_text is not None and htr_ready and not htr_err) else None,
                "rapid_exact_odometer": (_norm_num(rapid_odo) == gt_odo) if gt_odo is not None else None,
                "htr_exact_odometer": (_norm_num(htr_odo) == gt_odo) if (gt_odo is not None and htr_ready and not htr_err) else None,
                "rapid_ms": rapid_ms,
                "htr_ms": htr_ms if htr_ready else None,
                "htr_error": htr_err if htr_ready else htr_status,
            }
            odo_rows.append(row)
            grouped[stype].append(row)
            if (row["rapid_exact_odometer"] is False) or (row["htr_exact_odometer"] is False) or (htr_err and stype != "analog_odometer"):
                failed_cases.append(row)

    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_end = _process_rss_mb()

    output_dir.mkdir(parents=True, exist_ok=True)
    bill_fields = [
        "id", "type", "subtype", "level", "crop_count", "gt_text", "rapid_text", "htr_text",
        "rapid_cer", "htr_cer", "rapid_wer", "htr_wer",
        "rapid_exact_line", "htr_exact_line",
        "rapid_vendor", "htr_vendor", "rapid_invoice_no", "htr_invoice_no",
        "rapid_date", "htr_date", "rapid_total", "htr_total",
        "rapid_exact_vendor", "htr_exact_vendor",
        "rapid_exact_invoice_no", "htr_exact_invoice_no",
        "rapid_exact_date", "htr_exact_date",
        "rapid_exact_subtotal", "htr_exact_subtotal",
        "rapid_exact_tax", "htr_exact_tax",
        "rapid_exact_amount", "htr_exact_amount",
        "rapid_field_acc", "htr_field_acc",
        "rapid_field_cer", "htr_field_cer",
        "rapid_field_wer", "htr_field_wer",
        "rapid_item_amt_acc", "htr_item_amt_acc",
        "rapid_ms", "htr_ms", "htr_error",
    ]
    _write_csv(output_dir / "bill_comparison.csv", bill_rows, bill_fields)
    hw_rows = [r for r in bill_rows if r["type"] == "handwritten_bill"]
    pr_rows = [r for r in bill_rows if r["type"] == "printed_bill"]
    if hw_rows:
        _write_csv(output_dir / "handwritten_bill_comparison.csv", hw_rows, bill_fields)
        (output_dir / "handwritten_summary.json").write_text(json.dumps(_summarize_group(hw_rows, "handwritten_bill"), indent=2), encoding="utf-8")
    if pr_rows:
        _write_csv(output_dir / "printed_bill_comparison.csv", pr_rows, bill_fields)
        (output_dir / "printed_summary.json").write_text(json.dumps(_summarize_group(pr_rows, "printed_bill"), indent=2), encoding="utf-8")
    if line_crop_rows:
        _write_csv(
            output_dir / "bill_line_crops_comparison.csv",
            line_crop_rows,
            ["id", "type", "line_idx", "crop_w", "crop_h", "rapid_text", "rapid_conf", "htr_text", "htr_conf", "htr_ms", "htr_error", "exact_agree"],
        )
    _write_csv(
        output_dir / "odometer_comparison.csv",
        odo_rows,
        [
            "id", "type", "level", "gt_odometer", "rapid_odometer", "htr_odometer",
            "rapid_text", "htr_text", "rapid_cer", "htr_cer", "rapid_wer", "htr_wer",
            "rapid_exact_line", "htr_exact_line",
            "rapid_exact_odometer", "htr_exact_odometer",
            "rapid_ms", "htr_ms", "htr_error",
        ],
    )

    summary = {
        "manifest": str(manifest_path),
        "htr_status": htr_status,
        "decoder": decoder,
        "total_samples": len(samples),
        "memory": {
            "rss_start_mb": rss_start,
            "rss_after_htr_load_mb": rss_after_load,
            "rss_end_mb": rss_end,
            "python_peak_mb": round(py_peak_bytes / (1024.0 * 1024.0), 2),
        },
        "by_type": {k: _summarize_group(grouped[k], k) for k in (*BILL_TYPES, *ODO_TYPES) if grouped[k]},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "failed_cases.json").write_text(json.dumps(failed_cases, indent=2), encoding="utf-8")
    return summary


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark RapidOCR vs HTRNet on labeled manifests")
    ap.add_argument("--manifest", required=True, help="JSON manifest path")
    ap.add_argument("--output-dir", default="benchmarks/results", help="Output directory")
    ap.add_argument("--model-path", default=os.getenv("HTR_MODEL_PATH", "/opt/ocr/models/htrnet/best_model.pt"))
    ap.add_argument("--classes-path", default=os.getenv("HTR_CLASSES_PATH", "/opt/ocr/models/htrnet/classes.npy"))
    ap.add_argument("--decoder", default=os.getenv("HTR_DECODER", "greedy"), choices=("greedy", "beam"))
    ap.add_argument("--max-batch-size", type=int, default=int(os.getenv("HTR_MAX_BATCH_SIZE", "2")))
    ap.add_argument("--timeout", type=float, default=float(os.getenv("HTR_INFERENCE_TIMEOUT_SECONDS", "10")))
    ap.add_argument("--max-bill-regions", type=int, default=60)
    ap.add_argument("--save-crops-dir", default=None, help="Optional dir to save sample HTR input crops for visual audit")
    args = ap.parse_args()

    summary = run_benchmark(
        Path(args.manifest),
        Path(args.output_dir),
        model_path=args.model_path,
        classes_path=args.classes_path,
        decoder=args.decoder,
        timeout_seconds=args.timeout,
        max_batch_size=args.max_batch_size,
        max_bill_regions=args.max_bill_regions,
        save_crops_dir=Path(args.save_crops_dir) if args.save_crops_dir else None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
