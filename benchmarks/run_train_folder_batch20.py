"""Resumable local batch tester for all images in dataset/train/train/.

Reports progress, decision counts, and confidence levels every 20 images without
modifying production code, ONNX weights, or training/ground_truth/verified_200/*.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from decimal import Decimal, InvalidOperation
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
from analysis.pipeline import DashboardAnalyzer
from analysis.validation import format_response

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ANN_PATH = ROOT / "training" / "ground_truth" / "verified_200" / "annotations.json"
DEFAULT_INPUT_DIR = ROOT / "dataset" / "train" / "train"
DEFAULT_OUTPUT_DIR = ROOT / "benchmarks" / "train_folder_run"

ITER1_FLAGS = (
    "ODO_DIGITAL_FIELD_GUARD",
    "ODO_SKIP_ANALOG_DESKEW_FOR_DIGITAL",
    "ODO_DIGITAL_AUTO_ACCEPT",
)

_DAY = np.array([((i / 255.0) ** 1.6) * 255 for i in range(256)], dtype=np.uint8)
_NIGHT = np.array([((i / 255.0) ** 0.58) * 255 for i in range(256)], dtype=np.uint8)
_DIGITAL_TEXT_RE = re.compile(
    r"\b(?:ODO(?:METER)?|TOTAL|TR[I1L]?P(?:\s*[AB])?|GEAR|RANGE|BATTERY|SOC)\b|\b[0-2]?\d:[0-5]\d\b",
    re.I,
)


def _enhance(img: np.ndarray, lighting: str) -> np.ndarray:
    lut, clip = (_NIGHT, 3.0) if lighting == "night" else (_DAY, 2.5)
    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(cv2.LUT(img, lut), cv2.COLOR_BGR2LAB))
    bgr = cv2.cvtColor(
        cv2.merge((cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l_ch), a_ch, b_ch)),
        cv2.COLOR_LAB2BGR,
    )
    return cv2.addWeighted(bgr, 1.45, cv2.GaussianBlur(bgr, (0, 0), 2.0), -0.45, 0)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dec_eq(a: Any, b: Any) -> bool:
    if a is None or b is None or str(a).strip() == "" or str(b).strip() == "":
        return False
    try:
        return Decimal(str(a)) == Decimal(str(b))
    except (InvalidOperation, TypeError):
        return False


def _load_verified_gt() -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load ONLY human_verified + approved records from verified_200/annotations.json."""
    by_sha: Dict[str, Dict[str, Any]] = {}
    by_path: Dict[str, Dict[str, Any]] = {}
    if not ANN_PATH.is_file():
        return by_sha, by_path
    data = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    for rec in data:
        if rec.get("review_status") != "human_verified" or not rec.get("approved"):
            continue
        if rec.get("exact_mileage") is None:
            continue
        entry = {
            "exact_mileage": str(rec["exact_mileage"]),
            "odometer_type": rec.get("odometer_type") or "unknown",
            "split": rec.get("split"),
        }
        if rec.get("sha256"):
            by_sha[str(rec["sha256"]).lower()] = entry
        if rec.get("image_path"):
            norm = str(rec["image_path"]).replace("\\", "/").lstrip("./").lower()
            by_path[norm] = entry
    return by_sha, by_path


def _discover_images(input_dir: Path) -> List[Path]:
    files = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    files.sort(key=lambda p: p.relative_to(input_dir).as_posix().lower())
    return files


def _classify_type(gt_entry: Optional[Dict[str, Any]], raw_result: Dict[str, Any]) -> str:
    if gt_entry:
        t = str(gt_entry.get("odometer_type") or "").lower()
        if "digital" in t:
            return "digital"
        if "analog" in t or "mechanical" in t:
            return "analog"
    dash = str(raw_result.get("dashboardType") or "").lower()
    if dash in ("analog_dial", "analog_dial_possible"):
        return "analog"
    raw_ocr = raw_result.get("rawOcr") or []
    if any(_DIGITAL_TEXT_RE.search(str(o.get("text", ""))) for o in raw_ocr):
        return "digital"
    return "unknown"


def _round_or_none(val: Optional[float], digits: int = 3) -> Optional[float]:
    return round(float(val), digits) if val is not None else None


def _compute_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    errors = sum(1 for r in records if r.get("error"))
    with_reading = sum(1 for r in records if r.get("predicted_odometer") not in (None, ""))
    accepted = sum(1 for r in records if r.get("decision_state") == "accepted")
    review = sum(1 for r in records if r.get("decision_state") == "review")
    retake = sum(1 for r in records if r.get("decision_state") in ("retake", None) and not r.get("error"))
    empty = max(0, n - with_reading - errors)

    dig = sum(1 for r in records if r.get("odometer_type") == "digital")
    ana = sum(1 for r in records if r.get("odometer_type") == "analog")
    unk = sum(1 for r in records if r.get("odometer_type") not in ("digital", "analog"))

    # Pipeline confidence_level counts
    lvl_high = sum(1 for r in records if r.get("confidence_level") == "high")
    lvl_med = sum(1 for r in records if r.get("confidence_level") == "medium")
    lvl_low = sum(1 for r in records if r.get("confidence_level") == "low")
    lvl_none = n - lvl_high - lvl_med - lvl_low

    # Heuristic confidence stats & buckets
    confs = [float(r["confidence"]) for r in records if r.get("confidence") is not None]
    conf_min = _round_or_none(min(confs)) if confs else None
    conf_med = _round_or_none(statistics.median(confs)) if confs else None
    conf_max = _round_or_none(max(confs)) if confs else None
    b_lt50 = sum(1 for c in confs if c < 0.50)
    b_50_69 = sum(1 for c in confs if 0.50 <= c < 0.70)
    b_70_89 = sum(1 for c in confs if 0.70 <= c < 0.90)
    b_ge90 = sum(1 for c in confs if c >= 0.90)

    # Separate confidence medians for digital vs analog
    dig_confs = [float(r["confidence"]) for r in records if r.get("odometer_type") == "digital" and r.get("confidence") is not None]
    ana_confs = [float(r["confidence"]) for r in records if r.get("odometer_type") == "analog" and r.get("confidence") is not None]
    dig_conf_med = _round_or_none(statistics.median(dig_confs)) if dig_confs else None
    ana_conf_med = _round_or_none(statistics.median(ana_confs)) if ana_confs else None

    # Recognition score summary
    recs = [float(r["recognition_score"]) for r in records if r.get("recognition_score") is not None]
    rec_med = _round_or_none(statistics.median(recs)) if recs else None
    rec_ge95 = sum(1 for x in recs if x >= 0.95)

    # Latency
    lats = sorted(float(r["elapsed_ms"]) for r in records if r.get("elapsed_ms") is not None)
    med_ms = _round_or_none(statistics.median(lats), 1) if lats else None
    p95_ms = _round_or_none(lats[math.ceil(0.95 * len(lats)) - 1], 1) if lats else None

    # Verified GT subset
    gt_rows = [r for r in records if r.get("gt_exact_mileage") is not None]
    gt_n = len(gt_rows)
    gt_exact = sum(1 for r in gt_rows if r.get("exact_match") is True)
    false_accepted = sum(
        1 for r in gt_rows
        if r.get("decision_state") == "accepted" and r.get("exact_match") is not True
    )
    return {
        "processed": n,
        "errors": errors,
        "with_reading": with_reading,
        "empty": empty,
        "retake": retake,
        "review": review,
        "accepted": accepted,
        "digital": dig,
        "analog": ana,
        "unknown": unk,
        "confidence_level_counts": {
            "high": lvl_high,
            "medium": lvl_med,
            "low": lvl_low,
            "none": lvl_none,
        },
        "confidence_stats": {
            "min": conf_min,
            "median": conf_med,
            "max": conf_max,
            "buckets": {
                "<0.50": b_lt50,
                "0.50-0.69": b_50_69,
                "0.70-0.89": b_70_89,
                ">=0.90": b_ge90,
            },
            "digital_median": dig_conf_med,
            "analog_median": ana_conf_med,
        },
        "recognition_score_stats": {
            "median": rec_med,
            "count_ge_095": rec_ge95,
        },
        "median_ms": med_ms,
        "p95_ms": p95_ms,
        "gt_n": gt_n,
        "gt_exact_match": gt_exact,
        "false_accepted": false_accepted,
    }


def _fmt_progress_lines(label: str, s: Dict[str, Any]) -> List[str]:
    lc = s["confidence_level_counts"]
    cs = s["confidence_stats"]
    bk = cs["buckets"]
    rs = s["recognition_score_stats"]
    gt_part = f"GT={s['gt_exact_match']}/{s['gt_n']} FA={s['false_accepted']}"
    return [
        (
            f"  {label} | n={s['processed']} err={s['errors']} | "
            f"read={s['with_reading']} empty={s['empty']} ret={s['retake']} rev={s['review']} acc={s['accepted']} | "
            f"dig={s['digital']} ana={s['analog']} unk={s['unknown']} | "
            f"med={s['median_ms']}ms p95={s['p95_ms']}ms | {gt_part}"
        ),
        (
            f"  {label}-CONF | lvl(h/m/l/n)={lc['high']}/{lc['medium']}/{lc['low']}/{lc['none']} | "
            f"conf(min/med/max)={cs['min']}/{cs['median']}/{cs['max']} | "
            f"bkt(<.5/.5-.69/.7-.89/>=.9)={bk['<0.50']}/{bk['0.50-0.69']}/{bk['0.70-0.89']}/{bk['>=0.90']} | "
            f"recMed={rs['median']} rec>=.95={rs['count_ge_095']} | "
            f"digMed={cs['digital_median']} anaMed={cs['analog_median']}"
        ),
    ]


def _write_latest_md(
    out_path: Path,
    total_images: int,
    batch_num: int,
    last_start: int,
    last_end: int,
    batch_stats: Dict[str, Any],
    cum_stats: Dict[str, Any],
    flags_state: Dict[str, str],
    wall_s: float,
) -> None:
    def _main_row(scope: str, s: Dict[str, Any]) -> str:
        return (
            f"| {scope} | {s['processed']} | {s['errors']} | {s['with_reading']} | {s['empty']} | "
            f"{s['retake']} | {s['review']} | {s['accepted']} | "
            f"{s['digital']} | {s['analog']} | {s['unknown']} | "
            f"{s['median_ms']} | {s['p95_ms']} | {s['gt_exact_match']}/{s['gt_n']} | {s['false_accepted']} |"
        )

    def _conf_row(scope: str, s: Dict[str, Any]) -> str:
        lc = s["confidence_level_counts"]
        cs = s["confidence_stats"]
        bk = cs["buckets"]
        rs = s["recognition_score_stats"]
        return (
            f"| {scope} | {lc['high']}/{lc['medium']}/{lc['low']}/{lc['none']} | "
            f"{cs['min']} / {cs['median']} / {cs['max']} | "
            f"{bk['<0.50']}/{bk['0.50-0.69']}/{bk['0.70-0.89']}/{bk['>=0.90']} | "
            f"{rs['median']} ({rs['count_ge_095']} >=0.95) | "
            f"{cs['digital_median']} / {cs['analog_median']} |"
        )

    lines = [
        "# Train Folder Batch-20 Progress",
        "",
        f"- **Updated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Progress:** {cum_stats['processed']} / {total_images} ({cum_stats['processed'] / max(1, total_images) * 100:.1f}%)",
        f"- **Latest batch:** Batch {batch_num} ({last_start}–{last_end} / {total_images})",
        f"- **Elapsed wall time:** {wall_s:.1f}s",
        f"- **Flags:** `{' '.join(f'{k}={v}' for k, v in flags_state.items())}`",
        "",
        "## Decisions, Types, Latency & Verified GT",
        "",
        "| Scope | n | err | read | empty | ret | rev | acc | dig | ana | unk | med_ms | p95_ms | GT exact | FA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _main_row(f"Batch {batch_num} ({last_start}–{last_end})", batch_stats),
        _main_row("Cumulative", cum_stats),
        "",
        "## Confidence Summary",
        "",
        "| Scope | level (high/med/low/none) | conf min / med / max | buckets (<0.5 / 0.5-0.69 / 0.7-0.89 / >=0.9) | rec_score med | dig / ana conf med |",
        "|---|---|---|---|---|---|",
        _conf_row(f"Batch {batch_num} ({last_start}–{last_end})", batch_stats),
        _conf_row("Cumulative", cum_stats),
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run resumable batch-20 OCR test over dataset/train/train/.")
    ap.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument(
        "--flags",
        choices=("off", "on"),
        default="off",
        help="Set 'on' to force all 3 Iteration 1 flags=1; 'off' preserves env (default 0).",
    )
    ap.add_argument("--resume", action="store_true", help="Skip rel_path entries already in results.jsonl.")
    ap.add_argument("--limit", type=int, default=0, help="Optional max NEW images to process (0 = all).")
    args = ap.parse_args()

    if args.flags == "on":
        for f in ITER1_FLAGS:
            os.environ[f] = "1"
    else:
        for f in ITER1_FLAGS:
            os.environ.setdefault(f, "0")
    flags_state = {f: os.environ.get(f, "0") for f in ITER1_FLAGS}

    print("ACTIVE FLAGS: " + " ".join(f"{k}={v}" for k, v in flags_state.items()), flush=True)

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    summaries_path = output_dir / "batch_summaries.jsonl"
    progress_md_path = output_dir / "latest_progress.md"

    all_images = _discover_images(input_dir)
    total_images = len(all_images)

    done_paths = set()
    all_records: List[Dict[str, Any]] = []
    if args.resume and results_path.is_file():
        with results_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rp = rec.get("rel_path")
                if rp:
                    done_paths.add(rp)
                    all_records.append(rec)

    gt_by_sha, gt_by_path = _load_verified_gt()
    print(
        f"Discovered {total_images} images in {input_dir} | resume_skip={len(done_paths)} | "
        f"verified_gt_loaded={len(gt_by_sha)}",
        flush=True,
    )

    logging.getLogger("RapidOCR").setLevel(logging.ERROR)

    rapid = create_rapidocr()

    def run_ocr(img: np.ndarray):
        res = rapid(img, use_cls=False)
        if not res or not res.txts:
            return []
        return [
            {"text": str(t), "confidence": round(float(s), 4), "box": b.tolist() if hasattr(b, "tolist") else list(b)}
            for b, t, s in zip(res.boxes, res.txts, res.scores)
        ]

    det = DisplayDetector(
        ROOT / "runs/odo_detector/weights/best.onnx",
        threshold=0.35,
        output_format="raw_xywh",
        class_ids=(0,),
    )
    analyzer = DashboardAnalyzer(RapidOCRAdapter(run_ocr), _enhance, det)

    t_start = time.perf_counter()
    batch_records: List[Dict[str, Any]] = []
    batch_start_idx: Optional[int] = None
    batch_num = len(all_records) // args.batch_size
    new_processed = 0

    def flush_batch(end_idx: int) -> None:
        nonlocal batch_records, batch_start_idx, batch_num
        if not batch_records:
            return
        batch_num += 1
        b_start = batch_start_idx if batch_start_idx is not None else end_idx - len(batch_records) + 1
        b_stats = _compute_stats(batch_records)
        c_stats = _compute_stats(all_records)
        wall_s = time.perf_counter() - t_start

        summary = {
            "batch": batch_num,
            "range_start": b_start,
            "range_end": end_idx,
            "total_images": total_images,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "flags": flags_state,
            "batch_stats": b_stats,
            "cumulative_stats": c_stats,
            "wall_s": round(wall_s, 1),
        }
        with summaries_path.open("a", encoding="utf-8") as sfh:
            sfh.write(json.dumps(summary, ensure_ascii=False) + "\n")
            sfh.flush()

        _write_latest_md(
            progress_md_path,
            total_images,
            batch_num,
            b_start,
            end_idx,
            b_stats,
            c_stats,
            flags_state,
            wall_s,
        )

        print(f"=== Batch {batch_num}: {b_start}-{end_idx} / {total_images} (wall={wall_s:.1f}s) ===", flush=True)
        for line in _fmt_progress_lines("BATCH", b_stats):
            print(line, flush=True)
        for line in _fmt_progress_lines("CUMUL", c_stats):
            print(line, flush=True)

        batch_records = []
        batch_start_idx = None

    with results_path.open("a", encoding="utf-8") as rfh:
        for idx, img_path in enumerate(all_images, start=1):
            rel_path = img_path.relative_to(input_dir).as_posix()
            if rel_path in done_paths:
                continue
            if args.limit and new_processed >= args.limit:
                break

            repo_rel = ""
            try:
                repo_rel = img_path.relative_to(ROOT).as_posix().lower()
            except ValueError:
                pass

            gt_entry = gt_by_path.get(repo_rel)
            if gt_entry is None:
                try:
                    gt_entry = gt_by_sha.get(_sha256_file(img_path).lower())
                except Exception:
                    gt_entry = None

            t0 = time.perf_counter()
            row: Dict[str, Any] = {
                "index": idx,
                "filename": img_path.name,
                "rel_path": rel_path,
                "odometer_type": "unknown",
                "predicted_odometer": None,
                "decision_state": None,
                "confidence": None,
                "confidence_level": None,
                "recognition_score": None,
                "reason_codes": [],
                "elapsed_ms": None,
                "error": None,
                "gt_exact_mileage": gt_entry["exact_mileage"] if gt_entry else None,
                "exact_match": None,
            }
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    raise ValueError(f"cv2.imread returned None for {img_path.name}")
                with contextlib.redirect_stdout(io.StringIO()):
                    raw_res = analyzer.analyze(img)
                pub = format_response(raw_res)

                ext_odo = (pub.get("extractedData") or {}).get("odometer")
                cands_odo = [c for c in (pub.get("candidateParameters") or []) if c.get("field") == "odometer"]
                chosen = ext_odo if isinstance(ext_odo, dict) and ext_odo.get("value") is not None else (
                    cands_odo[0] if cands_odo and cands_odo[0].get("value") is not None else None
                )
                pred: Optional[str] = None
                conf: Optional[float] = None
                conf_level: Optional[str] = None
                rec_score: Optional[float] = None
                if isinstance(chosen, dict):
                    val = chosen.get("digits") if chosen.get("digits") is not None else chosen.get("value")
                    if val is not None:
                        pred = str(val)
                    conf = chosen.get("confidence")
                    conf_level = chosen.get("level")
                    rec_score = chosen.get("recognitionScore")
                    if rec_score is None:
                        rec_score = chosen.get("maxRecognitionScore")

                dec = pub.get("odometerDecision") or {}
                row["odometer_type"] = _classify_type(gt_entry, raw_res)
                row["predicted_odometer"] = pred
                row["decision_state"] = dec.get("state")
                row["confidence"] = round(float(conf), 4) if conf is not None else None
                row["confidence_level"] = str(conf_level) if conf_level in ("high", "medium", "low") else None
                row["recognition_score"] = round(float(rec_score), 4) if rec_score is not None else None
                row["reason_codes"] = list(dec.get("reasons") or [])
                if gt_entry is not None:
                    row["exact_match"] = _dec_eq(pred, gt_entry["exact_mileage"])
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["odometer_type"] = _classify_type(gt_entry, {})
                if gt_entry is not None:
                    row["exact_match"] = False

            row["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            rfh.write(json.dumps(row, ensure_ascii=False) + "\n")
            rfh.flush()

            all_records.append(row)
            if batch_start_idx is None:
                batch_start_idx = idx
            batch_records.append(row)
            new_processed += 1

            if len(batch_records) >= args.batch_size:
                flush_batch(idx)

    if batch_records:
        flush_batch(all_records[-1]["index"])

    c_stats = _compute_stats(all_records)
    print(f"DONE | new={new_processed} total={c_stats['processed']}/{total_images} | output={output_dir}", flush=True)


if __name__ == "__main__":
    main()
