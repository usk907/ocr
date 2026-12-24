"""Create a versioned guarded-review run with historical boxes as unapproved references.

The source annotation and current review run are read-only. The copied run has no
review decisions; a reviewer must reconfirm each referenced boundary in the UI.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "dataset/train/auto_labels"
DEFAULT_OUTPUT = ROOT / "dataset/train/auto_labels/legacy_reconfirm_v20261224"
ANNOTATIONS = ROOT / "training/annotations/detector_annotations.json"
EXPORT = ROOT / "training/detector_dataset/export_manifest.csv"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()
    source, output = args.source_run.resolve(), args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing versioned run: {output}")
    if not (source / "report.json").is_file() or not (source / "config.json").is_file():
        raise FileNotFoundError(f"Missing report.json or config.json under {source}")
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    rows = {r["image"]: r for r in report["images"]}
    if len(rows) != len(report["images"]):
        raise ValueError("Source run contains duplicate image names")
    source_images = Path(config["source"]).resolve()
    annotations = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    approved = [r for r in annotations["items"]
                if r.get("approved_by_human") is True
                and r.get("annotation_status") == "approved"
                and r.get("annotation_source") == "human"
                and r.get("type_selected_by_human") is True]
    exported = {r["file"]: r for r in csv.DictReader(EXPORT.open(encoding="utf-8-sig"))}
    references, excluded = {}, []
    for record in approved:
        name = record["file"]
        if name not in rows:
            excluded.append({"file": name, "sha256": record.get("sha256"),
                             "reason": "not in active guarded-review image inventory"})
            continue
        if name not in exported:
            raise ValueError(f"Approved source record lacks approved export row: {name}")
        src = source_images / name
        if not src.is_file() or sha(src) != record.get("sha256"):
            raise ValueError(f"Source image missing or hash mismatch: {name}")
        row = rows[name]
        if row.get("sha256") != record.get("sha256"):
            raise ValueError(f"Guarded run image hash mismatch: {name}")
        width, height = map(int, row["inference_dimensions"])
        box = [float(v) for v in record["bbox_xyxy"]]
        if (len(box) != 4 or not (0 <= box[0] < box[2] <= width
                                  and 0 <= box[1] < box[3] <= height)):
            raise ValueError(f"Invalid source box geometry: {name}")
        references[name] = {
            "bbox_xyxy": box,
            "source_sha256": record["sha256"],
            "source_annotation": "training/annotations/detector_annotations.json",
            "source_export_manifest": "training/detector_dataset/export_manifest.csv",
            "source_annotation_status": record["annotation_status"],
            "source_approved_by_human": record["approved_by_human"],
            "source_annotation_source": record["annotation_source"],
            "source_approved_at": record.get("approved_at"),
            "source_saved_at": record.get("saved_at"),
            "source_reviewer": record.get("reviewer"),
            "source_display_type": record["display_type"],
            "source_split": exported[name]["split"],
            "review_state": "REFERENCE_ONLY_REQUIRES_CURRENT_RECONFIRMATION",
            "counts_as_guarded_approval": False,
        }
    if len(references) != 41:
        raise ValueError(f"Expected 41 source approvals in this review inventory; found {len(references)}")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / "report.json", output / "report.json")
    shutil.copy2(source / "config.json", output / "config.json")
    (output / "legacy_reference_boxes.json").write_text(
        json.dumps({
            "schema_version": 1,
            "migration_id": "legacy_reference_reconfirm_v20261224",
            "created_by": "import_legacy_detector_references.py",
            "source_annotations_sha256": sha(ANNOTATIONS),
            "source_export_manifest_sha256": sha(EXPORT),
            "source_review_report_sha256": sha(source / "report.json"),
            "references": references,
            "excluded": excluded,
            "policy": {
                "imported_as_approved": False,
                "reviewer_identity_in_source": False,
                "explicit_guarded_boundary_confirmation_in_source": False,
                "current_reviewer_must_recheck_and_confirm": True,
                "source_records_unchanged": True,
            },
        }, indent=2) + "\n", encoding="utf-8")
    (output / "MIGRATION_README.md").write_text(
        "# Historical detector box references\n\n"
        "This is a new, versioned review run. The source annotations, original review run, "
        "and active guarded database were not edited. Historical boxes are prefilled only "
        "as visual references. They are not current approvals and do not count toward any "
        "training gate until a current reviewer supplies their name and confirms the full "
        "odometer display boundary in the review UI. No reviewer identity was added.\n\n"
        f"References included: {len(references)}. Excluded from this run: {len(excluded)}.\n",
        encoding="utf-8")
    print(json.dumps({"output": str(output), "reference_only_count": len(references),
                      "excluded_not_in_active_inventory": excluded,
                      "imported_as_approved": 0, "active_run_modified": False,
                      "source_annotation_modified": False}, indent=2))

if __name__ == "__main__":
    main()
