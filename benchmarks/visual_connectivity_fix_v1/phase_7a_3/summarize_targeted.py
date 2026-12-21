"""Summarize the targeted developer run and its local resource measurements."""
import csv
import json
from pathlib import Path
import statistics as stats
import sys

sys.path.insert(0, str(Path.cwd()))
import cv2
from analysis.adaptive_reconstruction import SOURCE_HASH, adaptive_verification
from analysis.digit_templates import load_real_templates

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "phase_7a_2"
COLUMNS = ("score", "dice", "iou", "correlation", "contour", "chamferPx",
           "gradient", "topology", "segmentAgreement")


def jsonl(name):
    return [json.loads(line) for line in (ROOT / name).open(encoding="utf-8")]


def read_csv(path):
    return list(csv.DictReader(path.open(encoding="utf-8", newline="")))


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=True) if isinstance(v, (list, tuple, dict))
                             else v for k, v in row.items()})


def mean(values):
    return stats.mean(values) if values else None


def markdown(name, body):
    (ROOT / name).write_text(body, encoding="utf-8")


def reading(row):
    return ((row["response"].get("extractedData") or {}).get("odometer") or {}).get("value")


def eligible_evaluations(row):
    return [(d, d["adaptive"]) for d in row["diagnostics"] if d.get("adaptive", {}).get("status") == "diagnostic"
            and not d["adaptive"]["cacheHit"]]


def main_summary():
    rows = jsonl("targeted_runtime.jsonl")
    failures = {r["sha256"]: r for r in read_csv(ROOT / "remaining_failure_manifest.csv")}
    recovered = {r["sha256"]: r for r in read_csv(ROOT / "recovered_regression_manifest.csv")}
    assert len(rows) == 57 and {r["sha256"] for r in rows} == failures.keys() | recovered.keys()
    prior = {r["sha256"]: r for r in read_csv(OLD / "targeted_results_comparison.csv")}
    run_metrics, profiles, digits, metrics = [], [], [], []
    false_accept_detail = []
    for row in rows:
        path = row["path"]
        photo = Path(path).name
        sha = row["sha256"]
        old = prior[sha]
        display = eligible_evaluations(row)
        odometer = ((row["response"].get("extractedData") or {}).get("odometer") or {})
        primary = next(((d, a) for d, a in display if d["trialName"] == row["response"].get("passUsed")), None)
        before = old["new_reading"]
        target = row["expected"].replace(".", "")
        current = str(reading(row)) if reading(row) is not None else ""
        if sha in recovered:
            stage = "recovered_regression"
        elif old["new_simulated_auto_accept"] == "True":
            stage = "false_acceptance"
        elif not current:
            stage = "blank"
        elif current.replace(".", "") == target:
            stage = "decimal_only"
        elif len(current.replace(".", "")) != len(target):
            stage = "count_mismatch"
        else:
            stage = "same_count_identity"
        run_metrics.append({
            "image": photo, "source_sha256": sha, "stage": stage, "expected": row["expected"],
            "label_status": row["labelStatus"], "previous_value": before, "current_value": current,
            "confidence": odometer.get("confidence"), "review": odometer.get("requiresReview"),
            "redo": row["response"].get("redoRequired"), "http": row["http"],
            "semantic_equal_to_phase_7a_2": row["previous_semantic_equal"],
            "diagnostic_windows": len(display),
            "max_adaptive_reliable_count": max((a["reliableCount"] for _, a in display), default=0),
            "max_legacy_reliable_count": max((d.get("reliableCount") or 0 for d in row["diagnostics"]), default=0),
            "adaptive_errors": sum(d.get("adaptive", {}).get("status") == "error" for d in row["diagnostics"]),
            "request_seconds": row["seconds"],
        })
        if stage == "false_acceptance":
            false_accept_detail.append((photo, row["expected"], current, odometer.get("confidence"),
                                        primary[1]["visualDigits"] if primary else "No evaluated selected window",
                                        primary[1]["reliableCount"] if primary else "—"))
        for index, (diag, result) in enumerate(display):
            profiles.append({"image": photo, "window": index, "trial": diag["trialName"],
                             "reading": diag["ocrReading"], "orientation": diag["orientation"],
                             "legacy_family": diag["family"], **result["profile"],
                             "independent_count": diag["independentDigitCount"],
                             "decimal_evidence": diag["decimalEvidence"],
                             "ocr_sequence_dice": result["ocrSequenceDice"],
                             "competing_sequence_dice": result["visualSequenceDice"]})
            for cell in result["cells"]:
                align = primary is not None and result is primary[1] and len(result["cells"]) == len(target)
                saved = target[cell["index"]] if align else None
                candidates = cell.get("candidates", {})
                if not candidates:
                    continue
                best = cell["visualDigit"]
                alternative = max((d for d in candidates if d != saved),
                                  key=lambda d: candidates[d]["score"])
                if align:
                    metrics.append((candidates[saved], candidates[alternative],
                                    cell["reliable"], best == saved, best == cell["ocrDigit"]))
                digits.append({"image": photo, "window": index, "trial": diag["trialName"],
                               "cell": cell["index"], "ocr_digit": cell["ocrDigit"], "visual_digit": best,
                               "reliable": cell["reliable"], "best_vs_second_margin": cell["margin"],
                               "saved_label_digit_proxy": saved, "strongest_non_label_digit": alternative if align else None,
                               "label_vs_alternative_margin": (candidates[saved]["score"] - candidates[alternative]["score"])
                               if align else None, "metrics_by_digit": candidates,
                               "transition": cell["transitionHypotheses"]})
    write_csv("targeted_results_comparison.csv", run_metrics)
    write_csv("display_characterization.csv", profiles)
    write_csv("digit_similarity_results.csv", digits)
    method_rows = []
    for key in COLUMNS:
        matched = [(a[key], b[key]) for a, b, *_ in metrics if a[key] is not None and b[key] is not None]
        more = sum(a < b if key == "chamferPx" else a > b for a, b in matched)
        method_rows.append({"method": key, "comparable_cells": len(matched), "label_mean": mean([a for a, _ in matched]),
                            "strongest_alternative_mean": mean([b for _, b in matched]),
                            "label_better": more})
    write_csv("similarity_method_comparison.csv", method_rows)
    groups, library = load_real_templates()
    annotations = {a["id"] + ".png": a for a in read_csv(ROOT / "digit_annotations.csv")}
    write_csv("template_library_manifest.csv", [
        {**annotations[t["crop"]], "filename": t["crop"], "source_sha256": t["source_sha256"],
         "excluded_group_tags": sorted(groups[t["source_sha256"]]), "aspect_ratio": t["aspect"],
         "stroke_to_height": t["stroke"], "mask_height": t["mask"].shape[0], "mask_width": t["mask"].shape[1]}
        for t in library])
    all_adaptive = [d["adaptive"] for r in rows for d in r["diagnostics"] if "adaptive" in d]
    complete = [a for a in all_adaptive if a["status"] == "diagnostic"]
    timings = [a["verificationSeconds"] for a in complete]
    fresh = [a["verificationSeconds"] for a in complete if not a["cacheHit"]]
    cached = [a["verificationSeconds"] for a in complete if a["cacheHit"]]
    pairs = jsonl("latency_pairs.jsonl")
    paired = {sha: [r for r in pairs if r["sha256"] == sha and r["shadow"]] for sha in {r["sha256"] for r in pairs}}
    latency = []
    for pair in paired.values():
        before, after = sorted(pair, key=lambda r: r["adaptive"])
        latency.append({"path": after["path"], "legacy_shadow_seconds": before["seconds"],
                        "adaptive_shadow_seconds": after["seconds"], "delta_seconds": after["seconds"] - before["seconds"],
                        "semantic_equal": {k: v for k, v in before["response"].items() if k != "processingTimeSec"}
                        == {k: v for k, v in after["response"].items() if k != "processingTimeSec"}})
    latency = sorted(latency, key=lambda r: r["path"])
    write_csv("latency_comparison.csv", latency)
    memory = json.loads((ROOT / "resource_observations.json").read_text(encoding="utf-8"))
    assets = Path("analysis/template_data")
    disk = sum(p.stat().st_size for p in assets.rglob("*") if p.is_file())
    actual_reliable = sum(bool(reliable) for _, _, reliable, _, _ in metrics)
    correct_reliable = sum(bool(reliable and right) for _, _, reliable, right, _ in metrics)
    risky = sum(bool(reliable and not right) for _, _, reliable, right, _ in metrics)
    delta = [r["delta_seconds"] for r in latency]
    errors = [a for a in all_adaptive if a["status"] == "error"]
    summary = {
        "http_200": sum(r["http"] == 200 for r in rows), "matched_saved_semantics": sum(r["previous_semantic_equal"] for r in rows),
        "adaptive_error_count": len(errors), "adaptive_error_examples": errors[:3],
        "unique_completed_windows": len(fresh), "cache_hit_calls": len(cached),
        "adaptive_status_counts": {status: sum(a["status"] == status for a in all_adaptive)
                                   for status in sorted({a["status"] for a in all_adaptive})},
        "reference_proxy_cells": len(metrics), "reliable_proxy": actual_reliable, "correct_reliable_proxy": correct_reliable,
        "incorrect_reliable_proxy": risky,
        "images_with_adaptive_windows": sum(bool(eligible_evaluations(row)) for row in rows),
        "digital_windows": sum(p["structure"] == "seven_segment" for p in profiles),
        "transition_cells": sum(bool(r["transition"]) for r in digits),
        "adaptive_ms_mean": mean(timings) * 1000, "adaptive_ms_max": max(timings) * 1000,
        "uncached_ms_mean": mean(fresh) * 1000, "cached_ms_mean": mean(cached) * 1000,
        "request_ms_delta_mean": mean(delta) * 1000, "request_ms_delta_max": max(delta) * 1000,
        "library_on_disk_bytes": disk, **memory,
        "shadow_gate_response": reading(next(r for r in pairs if not r["shadow"])),
        "shadow_gate_visual_outputs": len(next(r for r in pairs if not r["shadow"])["diagnostics"]),
    }
    (ROOT / "runtime_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    debug = ROOT / "debug_images" / "od51_blind_reference"
    od51 = next(r for r in rows if Path(r["path"]).name == "od51.jpg")
    source = OLD / "debug_images/final_od51/rotated_90_cw/localized_window.png"
    crop = cv2.imread(str(source))
    token = SOURCE_HASH.set(od51["sha256"])
    try:
        result = adaptive_verification(crop, "000000", debug_dir=debug)
    finally:
        SOURCE_HASH.reset(token)
    digit_reference = "816064"  # Visually transcribed only after the blind comparison.
    reference_lines = []
    for cell, digit in zip(result["cells"], digit_reference):
        values = cell.get("candidates", {})
        if not values:
            continue
        other = max((d for d in values if d != digit), key=lambda d: values[d]["score"])
        reference_lines.append(f"| {cell['index'] + 1} | {digit} | {cell['visualDigit']} | "
                               f"{values[digit]['score']:.3f} | {other} ({values[other]['score']:.3f}) | "
                               f"{cell['margin']:.3f} | {cell['reliable']} |")
    (ROOT / "od51_blind_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    markdown("od51_detailed_analysis.md",
             "# od51 clockwise reconstruction\n\n"
             "The 7A.2 full clockwise crop contains six digits. The region crop clips the far left of the first wheel. "
             "The blind probe used six placeholder digits to request six cells. The matcher ranked all ten identities "
             "per cell before the visible digits were compared. Same source and acquisition cohort templates were excluded.\n\n"
             f"The full crop produced `{result['visualDigits']}` with {result['reliableCount']} reliable cells. "
             f"The API recovered reading was `{reading(od51)}` and saved response semantics matched. "
             "The rightmost wheel has opposite polarity. The independent decimal diagnostics are in the request record.\n\n"
             "| Position | Visible | Visual best | Visible score | Best other | Best vs second margin | Reliable |\n"
             "|---:|---:|---:|---:|---:|---:|---|\n" + "\n".join(reference_lines)
             + "\n\n[Source and mask crops](debug_images/od51_blind_reference/) · "
             "[Per-digit hypotheses](od51_blind_verification.json)\n")
    markdown("false_acceptance_analysis.md", "# Four simulated false acceptances\n\n"
             "The saved labels remain provisional. The selected trial may expose a clipped or misaligned visual window. "
             "The adaptive evidence is diagnostic and all four API decisions matched Phase 7A.2.\n\n"
             "| Image | Saved label | API | Confidence | First selected-trial visual string | Reliable cells |\n"
             "|---|---:|---:|---:|---|---:|\n"
             + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in false_accept_detail) + "\n")
    markdown("resource_consumption.md",
             "# Local resource measurements\n\n"
             f"- Catalog disk size {disk:,} bytes across the manifest and original crop files. "
             f"Decoded crop and mask buffers {memory['residentTemplateArrayBytes']:,} bytes. "
             "Python and OpenCV overhead is excluded from the buffer measurement.\n"
             f"- Cached loader cold {memory['templateLoadSeconds']*1000:.1f} ms, "
             f"warm {memory['templateWarmSeconds']*1000:.4f} ms.\n"
             f"- Adaptive window work averaged {mean(timings)*1000:.1f} ms and peaked at {max(timings)*1000:.1f} ms. "
             f"Uncached averaged {mean(fresh)*1000:.1f} ms across {len(fresh)} windows. "
             f"Cached averaged {mean(cached)*1000:.1f} ms across {len(cached)} calls.\n"
             f"- Mean paired request delta {mean(delta)*1000:+.0f} ms and maximum {max(delta)*1000:+.0f} ms across "
             f"{len(delta)} photos with adaptive plus legacy shadow versus legacy shadow only. This is a small sequential local sample.\n"
             f"- Windows peak process working set {memory['finalPeakBytes']/2**20:.1f} MiB. It includes the application, "
             "RapidOCR, OpenCV, the test client and instrumentation. The run does not measure a two-vCPU deployment.\n")
    markdown("implementation_summary.md",
             "# Phase 7A.3 adaptive visual reconstruction\n\n"
             "Enable diagnostic comparison by setting both `OCR_VISUAL_SHADOW=1` and `OCR_VISUAL_ADAPTIVE=1`. "
             "The matcher uses the observed cell geometry, polarity and contrast to rank competing identities, draw "
             "full sequences and report per-method scores. Independent count and decimal evidence remain in the same "
             "shadow records. Ranking, confidence, review, redo and the API use the existing OCR decision path.\n\n"
             f"- Ran 54 remaining failed cases and the three 7A.2 recoveries. "
             f"{summary['http_200']}/57 returned HTTP 200 and {summary['matched_saved_semantics']}/57 matched "
             "the saved API response excluding processing time. Four simulated false acceptances persist.\n"
             f"- Adaptive diagnostics completed for {len(fresh)} distinct windows across "
             f"{summary['images_with_adaptive_windows']} requests, with {summary['digital_windows']} windows "
             f"supporting seven-segment geometry and {summary['transition_cells']} ambiguous cell transitions. "
             f"Detected {len(errors)} adaptive errors.\n"
             f"- On {len(metrics)} comparable cells in the first selected-trial window with a matching cell count, "
             f"{actual_reliable} met the diagnostic reliability gate, with {correct_reliable} agreeing with the "
             f"saved digit and {risky} disagreeing. This proxy assumes physical correspondence and provisional labels "
             "and includes mislocalized windows. Similarity scores are not calibrated probabilities.\n"
             f"- The blind od51 probe identified {result['reliableCount']} of six cells reliably. "
             "The actual crop and each candidate's scores are available in the detailed report.\n\n"
             "[Runtime comparison](targeted_results_comparison.csv) · [Per-method evaluation](similarity_method_comparison.csv) · "
             "[Display characteristics](display_characterization.csv) · [od51](od51_detailed_analysis.md) · "
             "[Resources](resource_consumption.md)\n")


if __name__ == "__main__":
    main_summary()

