#!/usr/bin/env python3
"""Human review workflow for an existing V3 batch result.

Creates a deterministic stratified queue and a Tkinter labeler. It never
changes the source predictions or auto-approves a model result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import collections
import re
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

STATUSES = ("NO_DETECTION", "NO_VALID_READING", "POSSIBLE_TRUNCATION",
            "LOW_CONFIDENCE", "REVIEW_REQUIRED", "CANDIDATE")
QUOTAS = {"NO_DETECTION": 12, "NO_VALID_READING": 12,
          "POSSIBLE_TRUNCATION": 12, "LOW_CONFIDENCE": 9,
          "REVIEW_REQUIRED": 9, "CANDIDATE": 6}
LABEL_FIELDS = ["relative_path", "status", "human_mileage", "decision",
                "display_type", "failure_category", "reviewer", "notes", "reviewed_at"]
FAILURE_CATEGORIES = ("unspecified", "box_misses_display", "box_truncated_digits",
                      "box_wrong_region", "poor_alignment_or_rotation", "rapidocr_character_error",
                      "digit_detector_incomplete", "digit_detector_duplicate_boxes",
                      "obscured_or_unreadable", "other")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample_score(row):
    """Sort severe examples first, then use stable seeded hash for ties."""
    v = row.get("v3") or {}
    reasons = set(v.get("uncertainty_reasons") or [])
    score = 0.0
    if not v.get("selected_candidate"):
        score += 4
    if "rotation_candidates_include_a_shorter_substring_reading" in reasons:
        score += 3
    if "one_or_more_rotations_contained_multiple_numeric_groups" in reasons:
        score += 2
    if "valid_rotations_disagree" in reasons:
        score += 2
    if "diagnostic_digit_detector_disagrees_with_rapidocr" in reasons:
        score += 1
    conf = v.get("detector_confidence")
    if conf is not None:
        score += max(0, 0.6 - float(conf))
    box = v.get("selected_bbox")
    if box:
        w, h = max(0, box[2] - box[0]), max(0, box[3] - box[1])
        if min(w, h) < 65:
            score += 0.5
    seed_key = f"v3-review-60-20261224|{row['relative_path']}".encode("utf-8")
    tie = hashlib.sha256(seed_key).hexdigest()
    return (-score, tie)


def create_sample(results_dir: Path, source_dir: Path, review_dir: Path):
    rows = read_json(results_dir / "results.json")
    selected = []
    for status in STATUSES:
        pool = [r for r in rows if (r.get("v3") or {}).get("status") == status]
        pool.sort(key=sample_score)
        selected.extend(pool[:QUOTAS[status]])
    if len(selected) != 60 or len({r["relative_path"] for r in selected}) != 60:
        raise RuntimeError("Could not construct a unique 60-image stratified sample")
    if (review_dir / "sample_manifest.json").exists() or (review_dir / "human_labels.json").exists():
        raise FileExistsError(f"Review files already exist in {review_dir}; refusing to overwrite them")
    items = []
    for index, row in enumerate(selected, 1):
        v = row.get("v3") or {}
        relative = row["relative_path"]
        # Match the existing runner's deterministic artifact key exactly.
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in relative)[:100]
        import hashlib as _hashlib
        suffix = _hashlib.sha1(relative.encode("utf-8")).hexdigest()[:8]
        artifact = f"{safe}_{suffix}.jpg"
        items.append({
            "sample_index": index,
            "relative_path": row["relative_path"],
            "original_path": str((source_dir / Path(row["relative_path"])).resolve()),
            "status": v.get("status"),
            "selected_candidate": v.get("selected_candidate"),
            "selected_angle": v.get("selected_angle"),
            "rotation_candidates": v.get("rotation_candidates", []),
            "digit_model_reading": v.get("digit_model_reading"),
            "digit_detections": v.get("digit_detections", []),
            "detector_confidence": v.get("detector_confidence"),
            "uncertainty_reasons": v.get("uncertainty_reasons", []),
            "overlay_path": str((results_dir / "overlays" / artifact).resolve()),
            "crop_path": str((results_dir / "crops" / artifact).resolve()) if v.get("selected_bbox") else None,
            "rotation_dir": str((results_dir / "review_rotations").resolve()),
            "rotation_stem": artifact[:-4],
            "display_type": "unclassified",
        })
    review_dir.mkdir(parents=True, exist_ok=True)
    (review_dir / "sample_manifest.json").write_text(
        json.dumps({"seed": "v3-review-60-20261224", "quotas": QUOTAS,
                    "selection_rule": "Highest failure-severity score per status; stable SHA-256 tie-break.",
                    "items": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    (review_dir / "human_labels.json").write_text("[]\n", encoding="utf-8")
    return items


def export_labels(review_dir: Path, labels):
    (review_dir / "human_labels.json").write_text(
        json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    with (review_dir / "human_labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        writer.writerows([{k: label.get(k, "") for k in LABEL_FIELDS} for label in labels])


class Reviewer:
    def __init__(self, manifest_path: Path):
        self.manifest_path = manifest_path
        self.review_dir = manifest_path.parent
        self.items = read_json(manifest_path)["items"]
        label_path = self.review_dir / "human_labels.json"
        self.labels = read_json(label_path) if label_path.exists() else []
        self.by_path = {x["relative_path"]: x for x in self.labels}
        self.index = 0
        self.root = tk.Tk()
        self.root.title("V3 mileage review — human approval required")
        self.root.geometry("1450x900")
        self.info = ttk.Label(self.root, text="", font=("Segoe UI", 11, "bold"))
        self.info.pack(fill="x", padx=10, pady=5)
        self.details = ttk.Label(self.root, text="", wraplength=1400, justify="left")
        self.details.pack(fill="x", padx=10, pady=3)
        self.images = ttk.Frame(self.root); self.images.pack(fill="both", expand=True)
        self.original_label = ttk.Label(self.images, text="Original")
        self.original_label.pack(side="left", fill="both", expand=True, padx=4)
        self.crop_label = ttk.Label(self.images, text="Detection overlay / crop")
        self.crop_label.pack(side="left", fill="both", expand=True, padx=4)
        self.rot_label = ttk.Label(self.images, text="Rotation candidates")
        self.rot_label.pack(side="left", fill="both", expand=True, padx=4)
        controls = ttk.Frame(self.root); controls.pack(fill="x", padx=10, pady=8)
        ttk.Label(controls, text="Actual mileage (preserves zeros/decimal):").grid(row=0, column=0, sticky="w")
        self.mileage = tk.StringVar(); ttk.Entry(controls, textvariable=self.mileage, width=28).grid(row=0, column=1, sticky="w", padx=5)
        ttk.Label(controls, text="Display type:").grid(row=0, column=2, sticky="e", padx=(20, 0))
        self.dtype = tk.StringVar(value="unclassified")
        ttk.Combobox(controls, textvariable=self.dtype, values=("unclassified", "mechanical", "digital", "mixed", "unclear"), width=14, state="readonly").grid(row=0, column=3, sticky="w", padx=5)
        ttk.Label(controls, text="Reviewer:").grid(row=0, column=4, sticky="e", padx=(20, 0))
        self.reviewer = tk.StringVar(); ttk.Entry(controls, textvariable=self.reviewer, width=18).grid(row=0, column=5, sticky="w", padx=5)
        ttk.Label(controls, text="Failure category:").grid(row=1, column=0, sticky="w")
        self.category = tk.StringVar(value="unspecified")
        ttk.Combobox(controls, textvariable=self.category, values=FAILURE_CATEGORIES, width=29, state="readonly").grid(row=1, column=1, sticky="w", padx=5)
        ttk.Label(controls, text="Notes:").grid(row=2, column=0, sticky="w", pady=6)
        self.notes = tk.StringVar(); ttk.Entry(controls, textvariable=self.notes, width=100).grid(row=2, column=1, columnspan=5, sticky="ew", padx=5)
        buttons = ttk.Frame(self.root); buttons.pack(fill="x", padx=10, pady=8)
        ttk.Button(buttons, text="← Previous", command=lambda: self.move(-1)).pack(side="left")
        ttk.Button(buttons, text="Save pending", command=lambda: self.save("PENDING")).pack(side="left", padx=8)
        ttk.Button(buttons, text="Approve mileage", command=lambda: self.save("APPROVED")).pack(side="left", padx=8)
        ttk.Button(buttons, text="Mark unreadable", command=lambda: self.save("UNREADABLE")).pack(side="left", padx=8)
        ttk.Button(buttons, text="Next →", command=lambda: self.move(1)).pack(side="left", padx=8)
        self.photos = []
        self.render()

    def load_photo(self, path, size):
        try:
            with Image.open(path) as im:
                im = im.convert("RGB"); im.thumbnail(size)
                photo = ImageTk.PhotoImage(im)
                self.photos.append(photo)
                return photo
        except (OSError, TypeError):
            return None

    def render(self):
        item = self.items[self.index]
        old = self.by_path.get(item["relative_path"], {})
        self.info.configure(text=f"{self.index + 1}/60  |  {item['relative_path']}  |  model status: {item['status']}  |  candidate: {item.get('selected_candidate') or 'none'} @ {item.get('selected_angle')}°  |  detector: {item.get('detector_confidence')}")
        rotations = " | ".join(f"{c.get('angle')}° {c.get('raw_text')!r} → {c.get('normalized_mileage') or '-'} ({c.get('ocr_confidence')})" for c in item.get("rotation_candidates", [])) or "none"
        self.details.configure(text=f"Rotations: {rotations}    Digit diagnostic: {item.get('digit_model_reading') or '-'} ({len(item.get('digit_detections', []))} boxes)    Reasons: {', '.join(item.get('uncertainty_reasons', [])) or 'none'}")
        self.mileage.set(old.get("human_mileage", "")); self.dtype.set(old.get("display_type", item.get("display_type", "unclassified")))
        self.reviewer.set(old.get("reviewer", "")); self.notes.set(old.get("notes", "")); self.category.set(old.get("failure_category", "unspecified"))
        self.photos = []
        self.crop_label.configure(text="Detection overlay")
        self.rot_label.configure(text="Selected detector crop")
        for label, path in ((self.original_label, item["original_path"]), (self.crop_label, item.get("overlay_path")), (self.rot_label, item.get("crop_path"))):
            photo = self.load_photo(path, (460, 590)) if path else None
            label.configure(image=photo, text="" if photo else "(not available)", compound="top")
        self.root.title(f"V3 mileage review — {item['status']} — {item['relative_path']}")

    def save(self, decision):
        item = self.items[self.index]
        value = self.mileage.get().strip()
        if decision == "APPROVED" and not value:
            messagebox.showerror("Mileage required", "Enter the actual mileage string before approving.")
            return
        if decision == "UNREADABLE": value = ""
        if decision == "APPROVED" and not re.fullmatch(r"\d+(?:\.\d+)?", value):
            messagebox.showerror("Invalid mileage", "Use digits and at most one decimal point. Leading zeros are preserved.")
            return
        from datetime import datetime, timezone
        record = {"relative_path": item["relative_path"], "status": item["status"],
                  "human_mileage": value, "decision": decision, "display_type": self.dtype.get(),
                  "failure_category": self.category.get(), "reviewer": self.reviewer.get().strip(), "notes": self.notes.get().strip(),
                  "reviewed_at": datetime.now(timezone.utc).isoformat()}
        self.by_path[item["relative_path"]] = record
        self.labels = [self.by_path[x["relative_path"]] for x in self.items if x["relative_path"] in self.by_path]
        export_labels(self.review_dir, self.labels)
        self.info.configure(text=self.info.cget("text") + f"  |  saved {decision}")

    def move(self, delta):
        self.index = max(0, min(len(self.items) - 1, self.index + delta)); self.render()

    def run(self): self.root.mainloop()


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def evaluate(results_path: Path, labels_path: Path, output_path: Path):
    rows = read_json(results_path)
    by_path = {r["relative_path"]: r for r in rows}
    labels = read_json(labels_path)
    reviewed = [x for x in labels if x.get("decision") in ("APPROVED", "UNREADABLE")]
    approved = [x for x in reviewed if x.get("decision") == "APPROVED"]
    pairs = [(x, by_path.get(x["relative_path"])) for x in approved]
    pairs = [(x, r) for x, r in pairs if r]
    exact = sum((r.get("v3") or {}).get("selected_candidate") == x.get("human_mileage") for x, r in pairs)
    edits = sum(levenshtein(str((r.get("v3") or {}).get("selected_candidate") or ""), str(x.get("human_mileage") or "")) for x, r in pairs)
    chars = sum(len(str(x.get("human_mileage") or "")) for x, _ in pairs)
    accepted = [(x, by_path.get(x["relative_path"])) for x in reviewed
                if (by_path.get(x["relative_path"]) or {}).get("v3", {}).get("status") == "CANDIDATE"]
    accepted = [(x, r) for x, r in accepted if r]
    correct_accepted = sum((r.get("v3") or {}).get("selected_candidate") == x.get("human_mileage")
                          for x, r in accepted if x.get("decision") == "APPROVED")
    categories = collections.Counter(x.get("failure_category", "unspecified") for x in reviewed)
    by_status = collections.Counter(x.get("status", "unknown") for x in reviewed)
    reason_counts = collections.Counter(reason for x in reviewed
        for reason in ((by_path.get(x["relative_path"]) or {}).get("v3", {}).get("uncertainty_reasons") or []))
    result = {
        "reviewed_decisions": len(reviewed), "human_approved_readings": len(approved),
        "unreadable_count": sum(x.get("decision") == "UNREADABLE" for x in reviewed),
        "exact_match_count": exact, "exact_match_accuracy": exact / len(pairs) if pairs else None,
        "character_error_rate": edits / chars if chars else None,
        "character_edit_distance_total": edits, "ground_truth_character_count": chars,
        "candidate_acceptance_reviewed": len(accepted),
        "candidate_acceptance_precision": correct_accepted / len(accepted) if accepted else None,
        "candidate_acceptance_correct": correct_accepted,
        "failure_category_counts": dict(categories), "reviewed_by_model_status": dict(by_status),
        "uncertainty_reason_counts": dict(reason_counts),
        "note": "Metrics use only human APPROVED labels for exact match/CER. Candidate acceptance precision treats each reviewed CANDIDATE as a predicted acceptance; UNREADABLE and mismatched labels count incorrect. Leading zeros and decimal points are compared as literal characters."
    }
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("benchmarks/v3_full_only_20261224"))
    parser.add_argument("--source", type=Path, default=Path("dataset/train/train"))
    parser.add_argument("--review-dir", type=Path, default=Path("benchmarks/v3_review_60_20261224"))
    parser.add_argument("--create-sample", action="store_true")
    parser.add_argument("--manifest-only", action="store_true", help="Create or validate sample manifest without opening the GUI")
    parser.add_argument("--evaluate", action="store_true", help="Calculate verified metrics from saved human labels")
    args = parser.parse_args()
    if args.create_sample:
        create_sample(args.results.resolve(), args.source.resolve(), args.review_dir.resolve())
    manifest = args.review_dir.resolve() / "sample_manifest.json"
    labels_path = args.review_dir.resolve() / "human_labels.json"
    if args.evaluate:
        evaluate(args.results.resolve() / "results.json", labels_path,
                 args.review_dir.resolve() / "evaluation_metrics.json")
        return
    if not manifest.exists():
        parser.error(f"Review manifest not found: {manifest}. Run with --create-sample first.")
    if args.manifest_only:
        print(f"Validated 60-image review sample: {manifest}")
        return
    Reviewer(manifest).run()


if __name__ == "__main__":
    main()
