"""Evaluate any OpenCV-DNN compatible ONNX odometer detector on detector_dataset_v2 splits.

Computes precision, recall, AP@0.5, AP@0.5:0.95 (101-pt COCO), mean best IoU,
class-wise recall (mechanical vs digital vs external), latency (mean/med/p95),
and process RSS memory. Never tunes thresholds on held-out test split.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.detector import DisplayDetector


def _rss_mb() -> float:
    try:
        if sys.platform == "win32":
            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    denom = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / denom if denom > 0 else 0.0


def _ap_at_iou(records: List[Dict[str, Any]], iou_thr: float) -> Tuple[float, float, float]:
    """Compute AP, precision, recall at confidence threshold used during prediction capture."""
    all_preds = []
    total_gt = sum(len(r["gt_boxes"]) for r in records)
    if total_gt == 0:
        return 0.0, 0.0, 0.0
    for idx, r in enumerate(records):
        for pr in r["preds"]:
            all_preds.append((pr["score"], idx, pr["xyxy"]))
    if not all_preds:
        return 0.0, 0.0, 0.0
    all_preds.sort(key=lambda x: -x[0])
    matched = [set() for _ in records]
    tp, fp = [], []
    for _score, img_i, pbox in all_preds:
        best_j, best_iou = -1, iou_thr
        for j, gbox in enumerate(records[img_i]["gt_boxes"]):
            if j in matched[img_i]:
                continue
            v = iou_xyxy(pbox, gbox)
            if v >= best_iou:
                best_iou, best_j = v, j
        if best_j >= 0:
            matched[img_i].add(best_j)
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    rec = tp_cum / float(total_gt)
    prec = tp_cum / np.maximum(1, tp_cum + fp_cum)
    # 101-point COCO AP interpolation
    ap = 0.0
    for r_thr in np.linspace(0.0, 1.0, 101):
        mask = rec >= r_thr
        ap += float(prec[mask].max()) if mask.any() else 0.0
    ap /= 101.0
    return round(ap, 4), round(float(prec[-1]), 4), round(float(rec[-1]), 4)


def eval_split(det: DisplayDetector, ds_dir: Path, rows: List[Dict[str, str]]) -> Dict[str, Any]:
    records = []
    lat_ms = []
    best_ious = []
    any_det = 0
    by_type: Dict[str, List[Tuple[bool, float]]] = {}
    for r in rows:
        sp = r["split"]
        img_p = ds_dir / "images" / sp / r["file"]
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        lab_p = ds_dir / "labels" / sp / (Path(r["file"]).stem + ".txt")
        gt_boxes = []
        for line in lab_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                _, cx, cy, bw, bh = map(float, parts)
                gt_boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        t0 = time.perf_counter()
        raw_preds = det.detect(img)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        preds = [
            {"score": float(p["score"]), "xyxy": [p["box"][0], p["box"][1], p["box"][0] + p["box"][2], p["box"][1] + p["box"][3]]}
            for p in raw_preds
        ]
        if preds:
            any_det += 1
        b_iou = max((iou_xyxy(p["xyxy"], g) for p in preds for g in gt_boxes), default=0.0)
        best_ious.append(b_iou)
        dt = r["display_type"]
        by_type.setdefault(dt, []).append((bool(preds), b_iou))
        records.append({"file": r["file"], "gt_boxes": gt_boxes, "preds": preds, "best_iou": b_iou})

    ap50, p50, r50 = _ap_at_iou(records, 0.50)
    aps = [_ap_at_iou(records, t)[0] for t in np.linspace(0.50, 0.95, 10)]
    lat_sorted = sorted(lat_ms)
    return {
        "n_images": len(records),
        "any_detection_count": any_det,
        "any_detection_rate": round(any_det / len(records), 4) if records else 0.0,
        "mean_best_iou": round(statistics.mean(best_ious), 4) if best_ious else 0.0,
        "median_best_iou": round(statistics.median(best_ious), 4) if best_ious else 0.0,
        "hits_iou_ge_0_5": sum(1 for v in best_ious if v >= 0.50),
        "recall_iou_ge_0_5": round(sum(1 for v in best_ious if v >= 0.50) / len(records), 4) if records else 0.0,
        "precision_at_0_5": p50,
        "recall_at_0_5": r50,
        "mAP50": ap50,
        "mAP50_95": round(float(np.mean(aps)), 4) if aps else 0.0,
        "by_display_type": {
            k: {
                "n": len(v),
                "det_any": sum(x[0] for x in v),
                "det_any_rate": round(sum(x[0] for x in v) / len(v), 4),
                "mean_iou": round(statistics.mean(x[1] for x in v), 4),
                "hits_iou_ge_0_5": sum(x[1] >= 0.50 for x in v),
                "recall_iou_ge_0_5": round(sum(x[1] >= 0.50 for x in v) / len(v), 4),
            }
            for k, v in sorted(by_type.items())
        },
        "latency_ms": {
            "mean": round(statistics.mean(lat_ms), 2) if lat_ms else 0.0,
            "median": round(statistics.median(lat_ms), 2) if lat_ms else 0.0,
            "p95": round(lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))], 2) if lat_sorted else 0.0,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ONNX detector on detector_dataset_v2")
    ap.add_argument("--model", type=Path, default=ROOT / "runs" / "odo_detector" / "weights" / "best.onnx")
    ap.add_argument("--dataset", type=Path, default=ROOT / "training" / "detector_dataset_v2")
    ap.add_argument("--input-size", type=int, default=640)
    ap.add_argument("--threshold", type=float, default=0.35)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "improvement_v2" / "detector_metrics.json")
    ap.add_argument("--sweep-val", action="store_true", help="Sweep conf/NMS strictly on val split (never test!)")
    args = ap.parse_args()

    rows = list(csv.DictReader((args.dataset / "export_manifest.csv").open("r", encoding="utf-8")))
    rss_before = _rss_mb()
    det = DisplayDetector(args.model, threshold=args.threshold, output_format="raw_xywh", class_ids=(0,), input_size=args.input_size, nms_threshold=args.nms, limit=5)
    rss_after = _rss_mb()

    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]
    ext_val_rows = [r for r in rows if r["split"] == "ext_val"]
    int_all_rows = [r for r in rows if r["source"] == "internal_human_approved"]

    report: Dict[str, Any] = {
        "model": str(args.model),
        "dataset": str(args.dataset),
        "input_size": args.input_size,
        "threshold": args.threshold,
        "nms_threshold": args.nms,
        "rss_before_mb": rss_before,
        "rss_after_load_mb": rss_after,
        "splits": {
            "internal_val": eval_split(det, args.dataset, val_rows),
            "internal_test": eval_split(det, args.dataset, test_rows),
            "external_val": eval_split(det, args.dataset, ext_val_rows),
            "internal_human_approved_42": eval_split(det, args.dataset, int_all_rows),
        },
        "rss_end_mb": _rss_mb(),
    }

    if args.sweep_val:
        sweep = []
        for thr in (0.15, 0.25, 0.35, 0.50):
            for nms in (0.35, 0.45, 0.60):
                d_s = DisplayDetector(args.model, threshold=thr, output_format="raw_xywh", class_ids=(0,), input_size=args.input_size, nms_threshold=nms, limit=5)
                res_v = eval_split(d_s, args.dataset, val_rows)
                sweep.append({"threshold": thr, "nms": nms, "mAP50": res_v["mAP50"], "mean_best_iou": res_v["mean_best_iou"], "recall_iou_ge_0_5": res_v["recall_iou_ge_0_5"], "any_detection_rate": res_v["any_detection_rate"]})
        report["val_only_threshold_nms_sweep"] = sweep

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "model": report["model"],
        "internal_val": {k: report["splits"]["internal_val"][k] for k in ("n_images", "any_detection_rate", "mean_best_iou", "recall_iou_ge_0_5", "mAP50", "mAP50_95")},
        "internal_test": {k: report["splits"]["internal_test"][k] for k in ("n_images", "any_detection_rate", "mean_best_iou", "recall_iou_ge_0_5", "mAP50", "mAP50_95")},
        "external_val": {k: report["splits"]["external_val"][k] for k in ("n_images", "any_detection_rate", "mean_best_iou", "recall_iou_ge_0_5", "mAP50", "mAP50_95")},
        "internal_42": {k: report["splits"]["internal_human_approved_42"][k] for k in ("n_images", "any_detection_rate", "mean_best_iou", "recall_iou_ge_0_5", "mAP50", "mAP50_95")},
    }, indent=2))


if __name__ == "__main__":
    main()
