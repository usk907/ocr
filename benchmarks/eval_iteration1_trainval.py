"""Evaluate Iteration 1 feature flags STRICTLY on train+val (132 images) only.

NEVER loads, evaluates, prints, or tunes on the held-out `test` split (47 images).
Compares:
  (a) baseline (all flags 0)
  (b) each flag enabled individually
  (c) all 3 flags enabled together
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import statistics
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List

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

ANN_PATH = ROOT / "training" / "ground_truth" / "verified_200" / "annotations.json"
OUT_PATH = ROOT / "benchmarks" / "iteration1_trainval_results.json"

_DAY = np.array([((i / 255.0) ** 1.6) * 255 for i in range(256)], dtype=np.uint8)
_NIGHT = np.array([((i / 255.0) ** 0.58) * 255 for i in range(256)], dtype=np.uint8)

FLAGS = (
    "ODO_DIGITAL_FIELD_GUARD",
    "ODO_SKIP_ANALOG_DESKEW_FOR_DIGITAL",
    "ODO_DIGITAL_AUTO_ACCEPT",
)

CONFIGS = [
    ("baseline_all_off", {}),
    ("only_field_guard", {"ODO_DIGITAL_FIELD_GUARD": "1"}),
    ("only_skip_deskew", {"ODO_SKIP_ANALOG_DESKEW_FOR_DIGITAL": "1"}),
    ("only_auto_accept", {"ODO_DIGITAL_AUTO_ACCEPT": "1"}),
    ("all_three_on", {f: "1" for f in FLAGS}),
]


def _enhance(img: np.ndarray, lighting: str) -> np.ndarray:
    lut, clip = (_NIGHT, 3.0) if lighting == "night" else (_DAY, 2.5)
    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(cv2.LUT(img, lut), cv2.COLOR_BGR2LAB))
    bgr = cv2.cvtColor(
        cv2.merge((cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l_ch), a_ch, b_ch)),
        cv2.COLOR_LAB2BGR,
    )
    return cv2.addWeighted(bgr, 1.45, cv2.GaussianBlur(bgr, (0, 0), 2.0), -0.45, 0)


def _dec_eq(a: Any, b: Any) -> bool:
    try:
        return Decimal(str(a)) == Decimal(str(b))
    except (InvalidOperation, TypeError):
        return False


def _summarize(recs: List[Dict[str, Any]], typ: str) -> Dict[str, Any]:
    sub = [r for r in recs if r["odometer_type"] == typ]
    n = len(sub)
    exact_num = sum(1 for r in sub if _dec_eq(r["pred"], r["gt"]))
    exact_str = sum(1 for r in sub if r["pred"] == r["gt"])
    acc = sum(1 for r in sub if r["accepted"])
    fa = sum(1 for r in sub if r["accepted"] and not _dec_eq(r["pred"], r["gt"]))
    rev = sum(1 for r in sub if r["decision_state"] == "review")
    ret = sum(1 for r in sub if r["decision_state"] == "retake")
    lats = sorted(r["ms"] for r in sub)
    return {
        "n": n,
        "exact_numeric": exact_num,
        "exact_string": exact_str,
        "accepted": acc,
        "false_accepted": fa,
        "false_accepted_files": [r["image"] for r in sub if r["accepted"] and not _dec_eq(r["pred"], r["gt"])],
        "accepted_files": [r["image"] for r in sub if r["accepted"]],
        "review": rev,
        "retake": ret,
        "median_ms": round(float(statistics.median(lats)), 1) if n else None,
        "p95_ms": round(float(lats[math.ceil(0.95 * n) - 1]), 1) if n else None,
    }


def main() -> None:
    ann = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    # STRICTLY train+val only! Zero test-split images ever loaded or evaluated.
    items = [
        r for r in ann
        if r.get("review_status") == "human_verified"
        and r.get("approved")
        and r.get("exact_mileage") is not None
        and r["split"] in ("train", "val")
    ]
    assert all(r["split"] in ("train", "val") for r in items)
    print(f"Loaded STRICT train+val pool: n={len(items)} (0 test images touched).", flush=True)

    rapid = create_rapidocr()

    def run_ocr(img: np.ndarray):
        res = rapid(img, use_cls=False)
        if not res or not res.txts:
            return []
        return [
            {"text": str(t), "confidence": round(float(s), 4), "box": b.tolist() if hasattr(b, "tolist") else list(b)}
            for b, t, s in zip(res.boxes, res.txts, res.scores)
        ]

    det = DisplayDetector(ROOT / "runs/odo_detector/weights/best.onnx", threshold=0.35, output_format="raw_xywh", class_ids=(0,))
    analyzer = DashboardAnalyzer(RapidOCRAdapter(run_ocr), _enhance, det)

    # Pre-decode ONLY train+val images once (132 images; zero disk variance across configs!)
    decoded = {}
    for r in items:
        img = cv2.imread(str(ROOT / r["image_path"]))
        if img is not None:
            decoded[r["sha256"]] = img

    all_results: Dict[str, Any] = {}
    baseline_exact: Dict[str, str] = {}

    for cfg_name, flag_map in CONFIGS:
        for f in FLAGS:
            os.environ[f] = flag_map.get(f, "0")
        t_cfg = time.perf_counter()
        recs = []
        for r in items:
            img = decoded[r["sha256"]]
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                raw = analyzer.analyze(img)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            pub = format_response(raw)
            ext_odo = (pub.get("extractedData") or {}).get("odometer")
            cands_odo = [c for c in (pub.get("candidateParameters") or []) if c.get("field") == "odometer"]
            pred = ""
            if isinstance(ext_odo, dict) and ext_odo.get("value") is not None:
                pred = str(ext_odo.get("digits") or ext_odo["value"])
            elif cands_odo and cands_odo[0].get("value") is not None:
                pred = str(cands_odo[0].get("digits") or cands_odo[0]["value"])
            recs.append({
                "image": r["image"],
                "split": r["split"],
                "odometer_type": r["odometer_type"],
                "gt": r["exact_mileage"],
                "pred": pred,
                "accepted": bool(pub.get("odometerAccepted")),
                "decision_state": (pub.get("odometerDecision") or {}).get("state"),
                "ms": ms,
            })

        if cfg_name == "baseline_all_off":
            baseline_exact = {x["image"]: x["pred"] for x in recs if _dec_eq(x["pred"], x["gt"])}
            regressions = []
            fixes = []
        else:
            regressions = [
                {"image": x["image"], "type": x["odometer_type"], "gt": x["gt"], "old": baseline_exact[x["image"]], "new": x["pred"]}
                for x in recs
                if x["image"] in baseline_exact and not _dec_eq(x["pred"], x["gt"])
            ]
            fixes = [
                {"image": x["image"], "type": x["odometer_type"], "gt": x["gt"], "new": x["pred"]}
                for x in recs
                if x["image"] not in baseline_exact and _dec_eq(x["pred"], x["gt"])
            ]

        dig_s = _summarize(recs, "digital_odometer")
        ana_s = _summarize(recs, "analog_odometer")
        elapsed = round(time.perf_counter() - t_cfg, 1)
        all_results[cfg_name] = {
            "flags": {f: os.environ[f] for f in FLAGS},
            "elapsed_sec": elapsed,
            "digital_odometer": dig_s,
            "analog_odometer": ana_s,
            "fixes": fixes,
            "regressions": regressions,
        }
        print(
            f"[{cfg_name}] {elapsed}s | DIG exact={dig_s['exact_numeric']}/{dig_s['n']} str={dig_s['exact_string']} acc={dig_s['accepted']} FA={dig_s['false_accepted']} rev={dig_s['review']} ret={dig_s['retake']} med={dig_s['median_ms']}ms p95={dig_s['p95_ms']}ms "
            f"| ANA exact={ana_s['exact_numeric']}/{ana_s['n']} str={ana_s['exact_string']} acc={ana_s['accepted']} FA={ana_s['false_accepted']} rev={ana_s['review']} ret={ana_s['retake']} med={ana_s['median_ms']}ms p95={ana_s['p95_ms']}ms "
            f"| fixes={len(fixes)} regs={len(regressions)}",
            flush=True,
        )

    for f in FLAGS:
        os.environ[f] = "0"
    OUT_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
