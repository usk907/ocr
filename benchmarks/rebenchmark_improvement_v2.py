"""Matched rebenchmark of improved V2 OCR + acceptance safety + numeric recognizer vs frozen baseline.

Reads frozen baseline results strictly read-only from benchmarks/train_results/results.jsonl
(NEVER modifies benchmarks/train_results/).
Writes all 8 required reports into benchmarks/improvement_v2/.
"""
from __future__ import annotations

import contextlib
import csv
import ctypes
from ctypes import wintypes
import html
import io
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.detector import DisplayDetector
from analysis.engine import RapidOCRAdapter
from analysis.model_runtime import create_rapidocr
from analysis.numeric_recognizer import recognize_padded_from_box
from analysis.pipeline import DashboardAnalyzer
from analysis.validation import format_response

BASELINE_JSONL = ROOT / "benchmarks" / "train_results" / "results.jsonl"
OUT_DIR = ROOT / "benchmarks" / "improvement_v2"
_DAY = np.array([((i / 255.0) ** 1.6) * 255 for i in range(256)], dtype=np.uint8)
_NIGHT = np.array([((i / 255.0) ** 0.58) * 255 for i in range(256)], dtype=np.uint8)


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


def _enhance(img: np.ndarray, lighting: str) -> np.ndarray:
    lut, clip = (_NIGHT, 3.0) if lighting == "night" else (_DAY, 2.5)
    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(cv2.LUT(img, lut), cv2.COLOR_BGR2LAB))
    bgr = cv2.cvtColor(cv2.merge((cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(bgr, 1.45, cv2.GaussianBlur(bgr, (0, 0), 2.0), -0.45, 0)


def _norm_num(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().replace(",", "").replace(" ", "")
    if not s or not re.fullmatch(r"\d+(?:\.\d+)?", s):
        return None
    if "." in s:
        ip, fp = s.split(".", 1)
        ip = ip.lstrip("0") or "0"
        fp = fp.rstrip("0")
        return f"{ip}.{fp}" if fp else ip
    return s.lstrip("0") or "0"


def _cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (0 if a == b else 1)))
        prev = cur
    return round(prev[-1] / float(len(ref)), 4)


def _lead_ok(gt_raw: str, pred_raw: str) -> bool:
    gd = re.sub(r"\D", "", gt_raw)
    pd = re.sub(r"\D", "", pred_raw)
    if not gd or not pd:
        return False
    return pd[0] == gd[0] and len(pd.split(".")[0]) >= len(gd.split(".")[0])


def _dec_ok(gt_raw: str, pred_raw: str) -> bool:
    if not pred_raw:
        return False
    g_has = "." in gt_raw
    p_has = "." in pred_raw
    if g_has != p_has:
        return False
    if g_has and p_has:
        return len(gt_raw.split(".")[1]) == len(pred_raw.split(".")[1])
    return True


def _metrics_for_key(rows: List[Dict[str, Any]], pred_key: str, lat_key: Optional[str] = None, scope_name: str = "all") -> Dict[str, Any]:
    n = len(rows)
    exact_str = sum(1 for r in rows if r.get(pred_key, "") == r["gt_text"])
    exact_num = sum(1 for r in rows if _norm_num(r.get(pred_key, "")) == r["gt_numeric"])
    lead_ok = sum(1 for r in rows if _lead_ok(r["gt_text"], r.get(pred_key, "")))
    dec_ok = sum(1 for r in rows if _dec_ok(r["gt_text"], r.get(pred_key, "")))
    empty = sum(1 for r in rows if not str(r.get(pred_key, "")).strip())
    cers = [_cer(r["gt_numeric"], _norm_num(r.get(pred_key, "")) or str(r.get(pred_key, ""))) for r in rows]
    lats = [float(r[lat_key]) for r in rows if lat_key and isinstance(r.get(lat_key), (int, float))]
    lats_s = sorted(lats)
    return {
        "scope": scope_name,
        "pipeline": pred_key,
        "n_gt": n,
        "exact_string_matches": exact_str,
        "exact_string_accuracy": round(exact_str / n, 4) if n else 0.0,
        "exact_numeric_matches": exact_num,
        "exact_numeric_accuracy": round(exact_num / n, 4) if n else 0.0,
        "cer": round(statistics.mean(cers), 4) if cers else 0.0,
        "leading_digit_accuracy": round(lead_ok / n, 4) if n else 0.0,
        "decimal_placement_accuracy": round(dec_ok / n, 4) if n else 0.0,
        "empty_count": empty,
        "failure_rate": round((n - exact_num) / n, 4) if n else 0.0,
        "mean_ms": round(statistics.mean(lats), 2) if lats else None,
        "median_ms": round(statistics.median(lats), 2) if lats else None,
        "p95_ms": round(lats_s[min(len(lats_s) - 1, int(round(0.95 * (len(lats_s) - 1))))], 2) if lats_s else None,
    }


def _acceptance_stats(rows: List[Dict[str, Any]], mode_key: str, pred_key: str, label: str) -> Dict[str, Any]:
    n = len(rows)
    accepted = [r for r in rows if r.get(mode_key) == "accepted"]
    correct_acc = sum(1 for r in accepted if _norm_num(r.get(pred_key, "")) == r["gt_numeric"])
    false_acc = len(accepted) - correct_acc
    rejected = n - len(accepted)
    return {
        "pipeline": label,
        "n_gt": n,
        "accepted_count": len(accepted),
        "acceptance_coverage": round(len(accepted) / n, 4) if n else 0.0,
        "correct_accepted": correct_acc,
        "false_accepted": false_acc,
        "accepted_precision": round(correct_acc / len(accepted), 4) if accepted else None,
        "false_acceptance_rate": round(false_acc / n, 4) if n else 0.0,
        "rejection_or_redo_rate": round(rejected / n, 4) if n else 0.0,
        "false_accepted_files": [r["filename"] for r in accepted if _norm_num(r.get(pred_key, "")) != r["gt_numeric"]],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_all = [json.loads(l) for l in BASELINE_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt_rows = sorted([r for r in base_all if r.get("gt_numeric")], key=lambda r: (r["category"], r["filename"]))
    print(f"Loaded {len(gt_rows)} verified GT rows from frozen baseline ({BASELINE_JSONL}).", flush=True)

    rss_start = _rss_mb()
    rapid = create_rapidocr()
    def run_ocr(img: np.ndarray):
        res = rapid(img, use_cls=False)
        if not res or not res.txts:
            return []
        return [{"text": str(t), "confidence": round(float(s), 4), "box": b.tolist() if hasattr(b, "tolist") else list(b)} for b, t, s in zip(res.boxes, res.txts, res.scores)]

    det = DisplayDetector(ROOT / "runs/odo_detector/weights/best.onnx", threshold=0.35, output_format="raw_xywh", class_ids=(0,))
    analyzer = DashboardAnalyzer(RapidOCRAdapter(run_ocr), _enhance, det)
    rss_loaded = _rss_mb()

    per_image: List[Dict[str, Any]] = []
    rss_peak = rss_loaded
    for r in gt_rows:
        img_p = Path(r["abs_path"])
        img = cv2.imread(str(img_p))
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            v2_raw = analyzer.analyze(img)
        v2_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pub = format_response(v2_raw)
        rss_peak = max(rss_peak, _rss_mb())

        ext_odo = (v2_raw.get("extractedData") or {}).get("odometer")
        cands_odo = [c for c in (v2_raw.get("candidateParameters") or []) if c.get("field") == "odometer" and not c.get("suppressed")]
        top_odo = cands_odo[0] if cands_odo else None

        new_v2_pred = ""
        new_v2_mode = "none"
        if isinstance(ext_odo, dict) and ext_odo.get("value") is not None:
            new_v2_pred = str(ext_odo.get("digits") or ext_odo["value"])
            new_v2_mode = "accepted" if pub.get("odometerAccepted") else "extracted_review"
        elif top_odo is not None and top_odo.get("value") is not None:
            new_v2_pred = str(top_odo.get("digits") or top_odo["value"])
            new_v2_mode = "candidate_only"

        # Separate numeric_recognizer padded-strip evaluation on top odometer box (non-mutating measurement)
        numrec_pred = new_v2_pred
        numrec_ms = 0.0
        if top_odo and top_odo.get("rawIndices"):
            t1 = time.perf_counter()
            box = v2_raw["rawOcr"][top_odo["rawIndices"][0]]["originalBox"]
            nr = recognize_padded_from_box(img, box, run_ocr, is_mechanical=(r["category"] == "analog_odometer"))
            numrec_ms = round((time.perf_counter() - t1) * 1000.0, 2)
            if nr.get("best"):
                numrec_pred = str(nr["best"]["digits"])

        # Keep consistent per-row accepted calculation in CSV and JSON.
        old_internal_mode = r.get("v2_mode", "none")
        new_internal_mode = "accepted" if (isinstance(ext_odo, dict) and ext_odo.get("value") is not None) else ("candidate_only" if top_odo else "none")
        row = {
            "filename": r["filename"],
            "category": r["category"],
            "gt_text": r["gt_text"],
            "gt_numeric": r["gt_numeric"],
            "det_status": r["det_status"],
            "baseline_rapidocr_pred": r["rapidocr_pred"],
            "baseline_rapidocr_ms": r["rapidocr_ms"],
            "baseline_legacy_pred": r["legacy_pred"],
            "baseline_legacy_ms": r["legacy_ms"],
            "baseline_v2_pred": r["v2_pred"],
            "baseline_v2_mode": old_internal_mode,
            "baseline_v2_ms": r["v2_ms"],
            "baseline_openocr_pred": r["openocr_pred"],
            "baseline_htrnet_pred": r["htrnet_pred"],
            "new_v2_pred": new_v2_pred,
            "new_v2_status": v2_raw["status"],
            "new_v2_redo": v2_raw["redoRequired"],
            "new_v2_internal_mode": new_internal_mode,
            "new_v2_public_accepted": bool(pub.get("odometerAccepted")),
            "new_v2_public_mode": "accepted" if pub.get("odometerAccepted") else ("extracted_review" if new_internal_mode == "accepted" else new_internal_mode),
            "new_v2_public_reasons": ";".join((pub.get("odometerDecision") or {}).get("reasons", [])),
            "new_v2_incomplete_flag": bool(top_odo and top_odo.get("suspectedIncomplete")),
            "new_v2_incomplete_evidence": json.dumps(top_odo.get("incompleteEvidence", [])) if top_odo else "[]",
            "new_v2_ms": v2_ms,
            "new_v2_plus_numrec_pred": numrec_pred,
            "new_v2_plus_numrec_ms": round(v2_ms + numrec_ms, 2),
        }
        per_image.append(row)
        print(f"  {r['filename']:15s} gt={r['gt_text']:8s} old={r['v2_pred']!r:9s}({old_internal_mode}) -> new={new_v2_pred!r:9s}(int={new_internal_mode},pub={pub.get('odometerAccepted')}) numrec={numrec_pred!r:9s} {v2_ms:.0f}ms", flush=True)

    # Recognition metrics across all / digital / analog
    rec_rows = []
    for scope_name, sub in (
        ("all", per_image),
        ("digital_odometer", [x for x in per_image if x["category"] == "digital_odometer"]),
        ("analog_odometer", [x for x in per_image if x["category"] == "analog_odometer"]),
    ):
        for pkey, lkey in (
            ("baseline_rapidocr_pred", "baseline_rapidocr_ms"),
            ("baseline_legacy_pred", "baseline_legacy_ms"),
            ("baseline_v2_pred", "baseline_v2_ms"),
            ("new_v2_pred", "new_v2_ms"),
            ("new_v2_plus_numrec_pred", "new_v2_plus_numrec_ms"),
        ):
            rec_rows.append(_metrics_for_key(sub, pkey, lkey, scope_name))

    acc_metrics = [
        _acceptance_stats(per_image, "baseline_v2_mode", "baseline_v2_pred", "baseline_v2_internal"),
        _acceptance_stats(per_image, "new_v2_internal_mode", "new_v2_pred", "new_v2_internal"),
        _acceptance_stats(per_image, "new_v2_public_mode", "new_v2_pred", "new_v2_public_odometerAccepted"),
    ]

    # Save CSVs & JSONs
    def write_csv(path: Path, data: List[Dict[str, Any]]) -> None:
        if not data:
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    write_csv(OUT_DIR / "per_image_predictions.csv", per_image)
    write_csv(OUT_DIR / "baseline_comparison.csv", rec_rows)
    failures = [x for x in per_image if _norm_num(x["new_v2_pred"]) != x["gt_numeric"]]
    write_csv(OUT_DIR / "failure_analysis.csv", failures)

    det_metrics_p = OUT_DIR / "detector_metrics.json"
    det_metrics = json.loads(det_metrics_p.read_text(encoding="utf-8")) if det_metrics_p.is_file() else {}

    (OUT_DIR / "recognition_metrics.json").write_text(json.dumps(rec_rows, indent=2), encoding="utf-8")
    (OUT_DIR / "acceptance_metrics.json").write_text(json.dumps(acc_metrics, indent=2), encoding="utf-8")

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_note": "Matched 21 verified GT images from dataset/train/train/ (11 digital, 10 analog hard subset; NOT general production accuracy).",
        "detector_note": "Production runs/odo_detector/weights/best.onnx evaluated on detector_dataset_v2. Retrained odo_detector_v2 pending CUDA/Colab training (CPU-only torch in local .venv).",
        "memory_mb": {"rss_start": rss_start, "rss_after_load": rss_loaded, "rss_peak": rss_peak},
        "detector_summary": {
            k: {m: v[m] for m in ("n_images", "any_detection_rate", "mean_best_iou", "recall_iou_ge_0_5", "mAP50", "mAP50_95")}
            for k, v in (det_metrics.get("splits") or {}).items()
        },
        "recognition_all": [r for r in rec_rows if r["scope"] == "all"],
        "acceptance": acc_metrics,
        "frozen_baseline_preserved": str(BASELINE_JSONL),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Standalone HTML report
    def esc(v: Any) -> str:
        return html.escape(str("" if v is None else v))
    rec_tr = "".join(
        f"<tr><td>{esc(r['scope'])}</td><td><b>{esc(r['pipeline'])}</b></td><td>{r['n_gt']}</td>"
        f"<td>{r['exact_numeric_matches']}/{r['n_gt']} ({r['exact_numeric_accuracy']*100:.1f}%)</td>"
        f"<td>{r['exact_string_matches']}/{r['n_gt']}</td><td>{r['cer']}</td>"
        f"<td>{r['leading_digit_accuracy']*100:.1f}%</td><td>{r['decimal_placement_accuracy']*100:.1f}%</td>"
        f"<td>{esc(r['mean_ms'])} / {esc(r['median_ms'])} / {esc(r['p95_ms'])}</td></tr>"
        for r in rec_rows
    )
    acc_tr = "".join(
        f"<tr><td><b>{esc(a['pipeline'])}</b></td><td>{a['accepted_count']}/{a['n_gt']}</td>"
        f"<td>{a['correct_accepted']}</td><td>{a['false_accepted']}</td>"
        f"<td>{esc(a['accepted_precision'])}</td><td>{a['false_acceptance_rate']*100:.1f}%</td>"
        f"<td>{esc(','.join(a['false_accepted_files']))}</td></tr>"
        for a in acc_metrics
    )
    img_tr = "".join(
        f"<tr><td>{esc(x['filename'])}</td><td>{esc(x['category'][:3])}</td><td><b>{esc(x['gt_text'])}</b></td>"
        f"<td>{esc(x['baseline_v2_pred'])} ({esc(x['baseline_v2_mode'])})</td>"
        f"<td>{esc(x['new_v2_pred'])} (int={esc(x['new_v2_internal_mode'])}, pub={esc(x['new_v2_public_accepted'])})</td>"
        f"<td>{esc(x['new_v2_plus_numrec_pred'])}</td><td>{esc(x['new_v2_incomplete_flag'])}</td><td>{esc(x['new_v2_incomplete_evidence'])}</td></tr>"
        for x in per_image
    )
    html_doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Improvement V2 Rebenchmark</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:20px;background:#f7f8fa;color:#222}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:12px;margin:10px 0}}
th,td{{border:1px solid #d5d8de;padding:6px 8px;text-align:left}}th{{background:#1f3a56;color:#fff}}
.note{{background:#fff8e1;border-left:4px solid #f0ad4e;padding:10px;margin:10px 0}}</style></head>
<body><h1>Odometer OCR Improvement V2 — Matched Rebenchmark</h1>
<div class="note"><b>Verified GT subset:</b> 21 images (11 digital, 10 analog; hard subset, NOT production accuracy).
<b>RSS Memory MB:</b> start={rss_start}, loaded={rss_loaded}, peak={rss_peak}.
<b>Detector retraining:</b> Pending CUDA/Colab training (CPU-only torch locally).</div>
<h2>Recognition Comparison</h2><table><tr><th>Scope</th><th>Pipeline</th><th>N</th><th>Exact Num</th><th>Exact Str</th><th>CER</th><th>Lead Dig</th><th>Dec OK</th><th>Mean/Med/P95 ms</th></tr>{rec_tr}</table>
<h2>False-Acceptance Safety</h2><table><tr><th>Pipeline</th><th>Accepted</th><th>Correct Acc</th><th>False Acc</th><th>Precision</th><th>FAR</th><th>False Files</th></tr>{acc_tr}</table>
<h2>Per-Image Results (21 Verified GT)</h2><table><tr><th>Image</th><th>Cat</th><th>GT</th><th>Baseline V2</th><th>New V2</th><th>New V2+NumRec</th><th>Incomplete Flag</th><th>Evidence</th></tr>{img_tr}</table>
</body></html>"""
    (OUT_DIR / "report.html").write_text(html_doc, encoding="utf-8")
    print(json.dumps({"recognition_all": summary["recognition_all"], "acceptance": acc_metrics, "memory_mb": summary["memory_mb"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
