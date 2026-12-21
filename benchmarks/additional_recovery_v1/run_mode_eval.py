"""Run baseline/shadow/enabled evaluation across the 31 target images and compare vs ground truth."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from starlette.datastructures import UploadFile

OUT_DIR = Path(__file__).resolve().parent
IMAGES_DIR = OUT_DIR / "images_31"
GT_PATH = OUT_DIR / "verified_ground_truth.csv"


def _load_gt() -> Dict[str, Dict[str, Any]]:
    gt = {}
    with GT_PATH.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gt[r["image"]] = r
    return gt


def _num_match(pred: Any, exp_str: str) -> bool:
    if pred is None or not exp_str:
        return False
    try:
        return abs(float(pred) - float(exp_str)) < 1e-6
    except Exception:
        return False


def _get_rss_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2), round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0, 0.0


def main_cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["disabled", "shadow", "enabled"], required=True)
    args = parser.parse_args()

    os.environ["OCR_VISUAL_SHADOW"] = "0"
    os.environ["OCR_VISUAL_ADAPTIVE"] = "0"
    os.environ["OCR_EXPERIMENTAL_RANKING"] = "0"
    if args.mode == "disabled":
        os.environ["OCR_ADDITIONAL_RECOVERY"] = "0"
        os.environ["OCR_ADDITIONAL_RECOVERY_SHADOW"] = "0"
    elif args.mode == "shadow":
        os.environ["OCR_ADDITIONAL_RECOVERY"] = "0"
        os.environ["OCR_ADDITIONAL_RECOVERY_SHADOW"] = "1"
    else:
        os.environ["OCR_ADDITIONAL_RECOVERY"] = "1"
        os.environ["OCR_ADDITIONAL_RECOVERY_SHADOW"] = "0"

    import main
    from analysis.additional_recovery import consume_last_audit

    gt = _load_gt()
    images = sorted((p for p in IMAGES_DIR.iterdir() if p.is_file()), key=lambda p: p.name.lower())
    rows: List[Dict[str, Any]] = []
    rss_start, peak_start = _get_rss_mb()

    for idx, p in enumerate(images, 1):
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        t0 = time.perf_counter()
        err = ""
        resp = None
        audit = None
        try:
            resp = asyncio.run(
                main.analyze_image(
                    request=None,
                    file=UploadFile(file=io.BytesIO(data), filename=p.name),
                    url=None,
                    image_url=None,
                    doc_type="odometer",
                )
            )
            audit = consume_last_audit()
        except Exception:
            err = traceback.format_exc()
        wall = round(time.perf_counter() - t0, 4)

        ext = ((resp or {}).get("extractedData") or {}).get("odometer") or {}
        cands = (resp or {}).get("candidateParameters") or []
        cand = next((c for c in cands if c.get("field") == "odometer"), {}) or {}
        meta = ext if ext.get("value") is not None else cand
        g = gt[p.name]
        verified = g["verified"].lower() == "true"
        exp = g["expected_numeric"]
        exact = verified and _num_match(ext.get("value"), exp)

        rows.append({
            "image": p.name,
            "sha256": sha,
            "verified": verified,
            "expected_numeric": exp,
            "status": (resp or {}).get("status"),
            "redoRequired": (resp or {}).get("redoRequired"),
            "extracted_reading": ext.get("value"),
            "candidate_reading": cand.get("value"),
            "exact_match": exact,
            "confidence": meta.get("confidence"),
            "level": meta.get("level"),
            "ocrConfidence": meta.get("ocrConfidence"),
            "decimalStatus": meta.get("decimalStatus"),
            "decimalPlacementConfidence": meta.get("decimalPlacementConfidence"),
            "requiresReview": meta.get("requiresReview"),
            "passUsed": (resp or {}).get("passUsed"),
            "processingTimeSec": (resp or {}).get("processingTimeSec"),
            "wall_sec": wall,
            "audit_triggered": (audit or {}).get("triggered"),
            "audit_decision": (audit or {}).get("decision"),
            "audit_gate_reason": (audit or {}).get("gate_reason"),
            "audit_proposed": (audit or {}).get("proposed_value"),
            "audit_ocr_calls": (audit or {}).get("ocr_calls"),
            "audit_elapsed_ms": (audit or {}).get("elapsed_ms"),
            "error": err.splitlines()[-1] if err else "",
        })
        print(
            f"[{args.mode} {idx}/{len(images)}] {p.name}: st={rows[-1]['status']} "
            f"ext={rows[-1]['extracted_reading']} exp={exp or 'UNV'} ok={exact} "
            f"dec={rows[-1]['audit_decision']} prop={rows[-1]['audit_proposed']} ({wall:.2f}s)",
            flush=True,
        )

    rss_end, peak_end = _get_rss_mb()
    out_csv = OUT_DIR / (
        "shadow_results.csv" if args.mode == "shadow"
        else "recovery_enabled_results.csv" if args.mode == "enabled"
        else "disabled_check_results.csv"
    )
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ver_rows = [r for r in rows if r["verified"]]
    exact_cnt = sum(1 for r in ver_rows if r["exact_match"])
    lats = sorted(float(r["wall_sec"]) for r in rows)
    p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))]
    print(
        f"=== MODE={args.mode} VerifiedExact={exact_cnt}/{len(ver_rows)} "
        f"AvgLat={sum(lats)/len(lats):.3f}s P95={p95:.3f}s Max={max(lats):.3f}s "
        f"RSS={rss_start}->{rss_end}MB Peak={peak_end}MB ===",
        flush=True,
    )


if __name__ == "__main__":
    main_cli()
