"""Import AI visual proposals into the detector workspace without approval."""
from __future__ import annotations
import csv, hashlib, json, shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "original_images"
ANN_DIR = ROOT / "annotations"
AI_DIR = ROOT / "ai_visual_annotations"
WORKSPACE = ANN_DIR / "detector_annotations.json"
QUEUE_PATH = ANN_DIR / "detector_review_queue.json"
VIS_GROUPS = ROOT / "annotation_tool" / "visual_groups.json"

UNCERTAIN = {
    "odo_0186.jpg": "Rotated low-contrast display; verify that the full odometer digit sequence is enclosed.",
    "odo_0385.jpg": "Small angled display partly obscured; verify complete sequence coverage and boundaries.",
    "odo_0704.jpg": "Rotated display; verify the proposed box includes the complete total-distance sequence.",
}
# Confirmed by direct side-by-side review. Similarity groups are conservative split groups;
# their member relation is not a claim that the vehicle identity is known.
CORRELATED_GROUPS = {
    "corr_same_vehicle_001": {"kind": "same_vehicle_visual_match", "files": ["odo_0309.jpg", "odo_0706.jpg"], "confidence": "high", "basis": "near-identical dashboard, bezel, and surroundings in original photos"},
    "corr_visual_similarity_001": {"kind": "similar_dashboard_style_vehicle_unconfirmed", "files": ["odo_0108.jpg", "odo_0505.jpg"], "confidence": "medium", "basis": "perceptual-hash candidate pair; grouped conservatively to prevent visual leakage"},
}

def load_json_recover_detector(path: Path):
    raw = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Previous workspace ended with an extra `]}` after an otherwise complete object.
        repaired = raw.rstrip()
        if repaired.endswith("\n}]\n}"):
            repaired = repaired[:-5] + "\n}"
            return json.loads(repaired)
        raise

def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def main():
    ai = json.loads((AI_DIR / "annotations.json").read_text(encoding="utf-8"))
    ai_detector = json.loads((AI_DIR / "detector_annotations.json").read_text(encoding="utf-8"))
    ai_by_file = {x["file"]: x for x in ai["items"]}
    det_by_file = {x["file"]: x for x in ai_detector["items"]}
    if len(ai["items"]) != 878 or len(ai_detector["items"]) != 878:
        raise SystemExit("Expected both AI inputs to contain 878 entries.")
    source_boxes = [x for x in ai["items"] if x.get("bbox_xyxy") is not None]
    if len(source_boxes) != 103:
        raise SystemExit(f"Expected 103 provisional boxes; found {len(source_boxes)}")
    visual_groups = json.loads(VIS_GROUPS.read_text(encoding="utf-8"))["files"]

    if QUEUE_PATH.exists():
        raise SystemExit("Review queue already exists; refusing to overwrite review progress. Remove it only when intentionally rebuilding the queue.")
    # Preserve a byte-for-byte backup before repairing/importing the existing workspace.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = ANN_DIR / f"detector_annotations_backup_{stamp}.json"
    if not backup.exists():
        shutil.copy2(WORKSPACE, backup)
    workspace = load_json_recover_detector(WORKSPACE)
    existing_items = list(workspace.get("items", []))
    by_file = {x["file"]: x for x in existing_items}
    by_hash = defaultdict(list)
    for x in existing_items:
        if x.get("sha256"):
            by_hash[x["sha256"]].append(x)

    group_by_file = {name: v["group_id"] for name, v in visual_groups.items()}
    corr_by_file = {}
    for gid, group in CORRELATED_GROUPS.items():
        for name in group["files"]:
            corr_by_file[name] = gid

    queue_items = []
    import_rows = []
    validation_errors = []
    approved_matches = 0
    merged_count = 0
    for source in source_boxes:
        f = source["file"]
        path = IMAGES / f
        if not path.is_file():
            validation_errors.append(f"missing image: {f}")
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != source.get("sha256"):
            validation_errors.append(f"source annotation hash mismatch: {f}")
            continue
        det = det_by_file.get(f)
        if not det or det.get("sha256") != sha or det.get("bbox_xyxy") != source.get("bbox_xyxy") or det.get("display_type") != source.get("display_type"):
            validation_errors.append(f"annotations.json / detector_annotations.json mismatch: {f}")
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            validation_errors.append(f"unreadable source image: {f}")
            continue
        height, width = frame.shape[:2]
        box = list(map(float, source["bbox_xyxy"]))
        if len(box) != 4 or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            validation_errors.append(f"invalid bbox bounds: {f} {box} for {width}x{height}")
            continue
        typ = source.get("display_type")
        if typ not in ("mechanical", "digital"):
            validation_errors.append(f"invalid display class: {f} {typ}")
            continue

        prior = by_file.get(f)
        match_kind = "filename_and_sha256" if prior and prior.get("sha256") == sha else None
        if not prior:
            prior = next((x for x in by_hash.get(sha, []) if x.get("file") == f), None)
            if prior:
                match_kind = "sha256"
        if prior and prior.get("sha256") != sha:
            validation_errors.append(f"workspace hash mismatch for same filename: {f}")
            continue
        if not prior:
            prior = {
                "image_id": source.get("image_id", Path(f).stem), "file": f, "sha256": sha,
                "width": width, "height": height, "bbox_xyxy": None, "display_type": "unknown",
                "type_is_provisional": True, "type_selected_by_human": False,
                "approved_by_human": False, "annotation_status": "unannotated",
                "group_id": group_by_file.get(f, "sha256_" + sha), "order": len(existing_items) + 1,
            }
            existing_items.append(prior)
            by_file[f] = prior
            by_hash[sha].append(prior)
            match_kind = "new_by_sha256_and_filename"

        is_approved = bool(prior.get("approved_by_human"))
        if is_approved:
            approved_matches += 1
            # Preserve approved geometry/class/state exactly; add provenance only.
            prior["ai_visual_import"] = {"bbox_xyxy": box, "display_type": typ, "source": "ai_visual_provisional", "approved": False, "sha256": sha}
        else:
            old_suggestion = prior.get("suggested_bbox_xyxy")
            if old_suggestion and old_suggestion != box:
                prior.setdefault("previous_suggestions", []).append({"bbox_xyxy": old_suggestion, "source": prior.get("proposal_source")})
            prior.update({
                "width": width, "height": height, "sha256": sha,
                "bbox_xyxy": box, "suggested_bbox_xyxy": box,
                "display_type": typ, "type_is_provisional": True,
                "type_hint_source": "ai_visual_annotations; human review required",
                "type_selected_by_human": False, "approved_by_human": False,
                "annotation_status": "suggestion_pending_review",
                "annotation_source": "ai_visual_provisional",
                "proposal_source": "ai_visual_annotations",
                "proposal_confidence": source.get("localization_confidence"),
                "proposal_confidence_calibrated": False,
                "visual_confidence_note": source.get("visual_review_confidence"),
                "semantic_review_status": "uncertain" if f in UNCERTAIN else "visual_contact_sheet_reviewed",
                "semantic_review_note": UNCERTAIN.get(f),
                "correlation_group_id": corr_by_file.get(f),
            })
            if not prior.get("group_id"):
                prior["group_id"] = group_by_file.get(f, "sha256_" + sha)
        merged_count += 1

        # The 103-item queue is proposal-only. Approved filename collisions are locked and visible.
        if is_approved:
            qbox = list(prior["bbox_xyxy"]) if prior.get("bbox_xyxy") else None
            q = dict(prior)
            q.update({
                "bbox_xyxy": qbox,
                "suggested_bbox_xyxy": box,
                "approved_by_human": True,
                "annotation_status": "approved_existing_protected",
                "type_is_provisional": False,
                "type_selected_by_human": True,
                "queue_protected_reason": "Human-approved workspace annotation already exists; this proposal cannot replace it.",
            })
        else:
            q = dict(prior)
            q.update({"bbox_xyxy": box, "suggested_bbox_xyxy": box, "approved_by_human": False, "annotation_status": "suggestion_pending_review", "type_is_provisional": True, "type_selected_by_human": False})
        q["ai_proposal_bbox_xyxy"] = box
        q["ai_proposal_display_type"] = typ
        q["ai_proposal_source"] = "ai_visual_annotations"
        q["ai_proposal_semantic_status"] = "uncertain" if f in UNCERTAIN else "contact_sheet_reviewed"
        q["ai_proposal_semantic_note"] = UNCERTAIN.get(f)
        queue_items.append(q)
        import_rows.append({
            "file": f, "image_id": source.get("image_id"), "sha256": sha,
            "bbox_xyxy": json.dumps(box), "display_type": typ, "width": width, "height": height,
            "match_method": match_kind, "matched_existing_approved": is_approved,
            "queue_status": q["annotation_status"], "semantic_review_status": q["ai_proposal_semantic_status"],
            "human_approved": False, "annotation_source": "ai_visual_annotations",
        })

    if validation_errors:
        raise SystemExit("Import validation failed:\n" + "\n".join(validation_errors[:30]))
    if len(queue_items) != 103:
        raise SystemExit(f"Queue must contain 103 proposals, got {len(queue_items)}")

    # Group exact duplicates and confirmed/similar visual sets without changing human labels.
    for item in existing_items:
        if item["file"] in corr_by_file:
            item["correlation_group_id"] = corr_by_file[item["file"]]
    workspace["schema_version"] = max(1, workspace.get("schema_version", 1))
    workspace["classes"] = {"0": "mechanical_odometer", "1": "digital_odometer"}
    workspace["items"] = existing_items
    workspace["ai_visual_import"] = {"source": "training/ai_visual_annotations/annotations.json + detector_annotations.json", "proposal_count": 103, "human_approved_by_import": 0, "existing_approved_collisions_preserved": approved_matches, "imported_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    write_json(WORKSPACE, workspace)
    write_json(QUEUE_PATH, {"schema_version": 1, "classes": workspace["classes"], "queue_name": "AI visual box review; 103 imported proposals", "source": "ai_visual_annotations", "items": queue_items})
    with (ANN_DIR / "ai_visual_import_manifest.csv").open("w", newline="", encoding="utf-8") as fobj:
        w = csv.DictWriter(fobj, fieldnames=list(import_rows[0])); w.writeheader(); w.writerows(import_rows)
    with (ANN_DIR / "uncertain_detector_proposals.csv").open("w", newline="", encoding="utf-8") as fobj:
        fields = ["file", "sha256", "bbox_xyxy", "display_type", "uncertainty_reason", "annotation_status"]
        w = csv.DictWriter(fobj, fieldnames=fields); w.writeheader()
        for x in queue_items:
            if x.get("ai_proposal_semantic_status") == "uncertain":
                w.writerow({"file": x["file"], "sha256": x["sha256"], "bbox_xyxy": json.dumps(x["ai_proposal_bbox_xyxy"]), "display_type": x["ai_proposal_display_type"], "uncertainty_reason": x["ai_proposal_semantic_note"], "annotation_status": x["annotation_status"]})
    write_json(ROOT / "manifests" / "correlated_visual_groups.json", {
        "description": "Conservative visual correlation groups. IDs indicate a split-leakage grouping, not verified vehicle ownership unless stated.",
        "groups": CORRELATED_GROUPS,
        "exact_duplicate_groups": json.loads((ROOT / "manifests" / "duplicate_groups.json").read_text(encoding="utf-8"))["exact_duplicate_groups"],
        "method_note": "Visual similarity is a proxy; vehicle/session metadata is unavailable. Group candidates are conservatively held in one split.",
    })
    print(json.dumps({"source_proposals": len(queue_items), "workspace_items": len(existing_items), "existing_approved_preserved": sum(bool(x.get("approved_by_human")) for x in existing_items), "proposal_filename_sha_matches": sum(r["match_method"] == "filename_and_sha256" for r in import_rows), "new_workspace_entries": sum(r["match_method"] == "new_by_sha256_and_filename" for r in import_rows), "already_approved_collisions": approved_matches, "human_approved_by_import": 0, "uncertain": len(UNCERTAIN), "backup": str(backup)}, indent=2))

if __name__ == "__main__":
    main()
