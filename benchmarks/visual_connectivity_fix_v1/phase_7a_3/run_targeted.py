"""Run the 54 remaining failures and three recovered cases through /analyze."""
import contextlib
import csv
import ctypes
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
from fastapi.testclient import TestClient
import numpy as np
import main
from analysis.digit_templates import load_real_templates

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "phase_7a_2"


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def semantic(body):
    return {k: v for k, v in body.items() if k != "processingTimeSec"}


def dump(data):
    return json.dumps(data, ensure_ascii=True, default=lambda value: value.item()
                      if isinstance(value, np.generic) else str(value))


def peak_working_set():
    if sys.platform != "win32":
        return None
    from ctypes import wintypes
    class ProcessMemory(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (key, ctypes.c_size_t) for key in (
                "peak", "working", "quota_peak", "quota", "nonpaged_peak",
                "nonpaged", "pagefile", "pagefile_peak")]
    memory = ProcessMemory()
    memory.cb = ctypes.sizeof(memory)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    function = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    function.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD)
    return int(memory.peak) if function(kernel.GetCurrentProcess(), ctypes.byref(memory), memory.cb) else None


def run(client, row, adaptive, debug=False, shadow=True):
    os.environ["OCR_VISUAL_SHADOW"] = "1" if shadow else "0"
    os.environ["OCR_VISUAL_ADAPTIVE"] = "1" if adaptive else "0"
    os.environ.pop("OCR_VISUAL_DEBUG_DIR", None)
    photo = Path(row["path"])
    if debug:
        os.environ["OCR_VISUAL_DEBUG_DIR"] = str(ROOT / "debug_images" / "final" / photo.stem.replace(" ", "_"))
    log = io.StringIO()
    diagnostics, errors = [], []
    data = photo.read_bytes()
    started = perf_counter()
    with contextlib.redirect_stdout(log), patch("analysis.visual_pipeline.emit_shadow_result", diagnostics.append):
        result = client.post("/analyze", files={"file": (photo.name, data, "application/octet-stream")})
    elapsed = perf_counter() - started
    body = result.json() if result.status_code == 200 else {"text": result.text}
    for line in log.getvalue().splitlines():
        if "SHADOW-ERROR]" in line:
            errors.append(line)
    return {"path": row["path"], "sha256": row["sha256"], "adaptive": adaptive, "shadow": shadow,
            "expected": row["expected_reading"], "labelStatus": row["label_verification_status"],
            "seconds": elapsed, "http": result.status_code, "response": body, "diagnostics": diagnostics,
            "errors": errors, "debug": debug}


def digits(reading):
    return str(reading).replace(".", "") if reading else ""


if __name__ == "__main__":
    failures = csv_rows(ROOT / "remaining_failure_manifest.csv")
    recovered = csv_rows(ROOT / "recovered_regression_manifest.csv")
    comparison = {row["sha256"]:row for row in csv_rows(OLD / "targeted_results_comparison.csv")}
    baseline = {row["sha256"]:row["response"] for row in
                (json.loads(line) for line in (OLD / "targeted_mode_0_final.jsonl").open(encoding="utf-8"))}

    def priority(row):
        previous = comparison[row["sha256"]]
        expected, current = digits(row["expected_reading"]), digits(previous["new_reading"])
        false_accept = previous["new_simulated_auto_accept"] == "True"
        return (not (expected != current and len(expected) == len(current)), not false_accept,
                expected != current, not bool(current), row["path"])

    failures.sort(key=priority)
    started = perf_counter()
    group_index, library = load_real_templates()
    load_seconds = perf_counter() - started
    warm = perf_counter()
    assert load_real_templates()[1] is library
    warm = perf_counter() - warm
    client = TestClient(main.app, raise_server_exceptions=False)
    initial_peak = peak_working_set()
    with (ROOT / "targeted_runtime.jsonl").open("w", encoding="utf-8", buffering=1) as sink:
        for index, row in enumerate(failures + recovered, 1):
            result = run(client, row, adaptive=True)
            result["previous_semantic_equal"] = semantic(result["response"]) == semantic(baseline[row["sha256"]])
            sink.write(dump(result) + "\n")
            print(index, row["path"], result["http"], round(result["seconds"], 3), flush=True)
    target_peak = peak_working_set()
    false_accepts = [r for r in failures if comparison[r["sha256"]]["new_simulated_auto_accept"] == "True"]
    probes = false_accepts + [r for r in recovered if Path(r["path"]).name in ("od51.jpg", "od7.jpg")]
    with (ROOT / "latency_pairs.jsonl").open("w", encoding="utf-8", buffering=1) as sink:
        for index, row in enumerate(probes):
            for mode in (False, True) if index % 2 == 0 else (True, False):
                sink.write(dump(run(client, row, adaptive=mode)) + "\n")
        # Inspect gate isolation with the adaptive flag set, while shadow is off.
        sink.write(dump(run(client, probes[-1], adaptive=True, shadow=False)) + "\n")
    with (ROOT / "debug_runtime.jsonl").open("w", encoding="utf-8", buffering=1) as sink:
        debug_cases = {r["sha256"]: r for r in probes + failures[:4]
                       + [r for r in failures if Path(r["path"]).name in ("odo_0673.jpg", "odo_0674.jpg", "odo_0764.jpg")]}
        for row in debug_cases.values():
            sink.write(dump(run(client, row, adaptive=True, debug=True)) + "\n")
    (ROOT / "resource_observations.json").write_text(json.dumps({
        "templateLoadSeconds": load_seconds, "templateWarmSeconds": warm,
        "templates": len(library), "enrolledSources": len(group_index),
        "residentTemplateArrayBytes": sum(x["original_crop"].nbytes + x["mask"].nbytes for x in library),
        "beforeRequestsPeakBytes": initial_peak, "targetedPeakBytes": target_peak,
        "finalPeakBytes": peak_working_set()
    }, indent=2), encoding="utf-8")

