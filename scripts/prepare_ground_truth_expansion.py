"""Reconcile all existing ground-truth/annotation sources and build a stratified 200-image review queue.

Preserves original images and existing verified labels without modification.
Never marks OCR predictions as verified. Keeps exact SHA-256 and dHash (Hamming<=4)
clusters in one split to prevent leakage across train/val/test.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "dataset" / "train" / "train"
OUT_DIR = ROOT / "training" / "ground_truth"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64(img: np.ndarray) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def image_quality_tags(img: np.ndarray) -> Dict[str, Any]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_b = float(gray.mean())
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare = float(np.mean(gray >= 250))
    tags = []
    tags.append("night" if mean_b < 75.0 else "day")
    if lap < 45.0:
        tags.append("blur")
    if glare >= 0.03:
        tags.append("glare")
    h, w = img.shape[:2]
    if h > w:
        tags.append("portrait")
    return {
        "width": w,
        "height": h,
        "brightness": round(mean_b, 1),
        "laplacian_var": round(lap, 1),
        "glare_frac": round(glare, 4),
        "tags": tags,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load existing verified readings & boxes keyed by SHA-256
    gt_rec_by_sha: Dict[str, Dict[str, Any]] = {}
    gt_rec_p = ROOT / "benchmarks" / "phase_implementation_20261221" / "phase2_data" / "ground_truth_reconciled.json"
    if gt_rec_p.is_file():
        for rec in json.loads(gt_rec_p.read_text(encoding="utf-8")):
            if rec.get("sha256"):
                gt_rec_by_sha[rec["sha256"]] = rec

    v31_by_sha: Dict[str, Dict[str, Any]] = {}
    v31_p = ROOT / "benchmarks" / "additional_recovery_v1" / "verified_ground_truth.csv"
    if v31_p.is_file():
        for row in csv.DictReader(v31_p.open("r", encoding="utf-8")):
            if row.get("sha256"):
                v31_by_sha[row["sha256"].strip()] = row

    det_split_by_sha: Dict[str, str] = {}
    det_box_by_sha: Dict[str, List[float]] = {}
    det_m_p = ROOT / "training" / "detector_dataset" / "export_manifest.csv"
    if det_m_p.is_file():
        for row in csv.DictReader(det_m_p.open("r", encoding="utf-8")):
            det_split_by_sha[row["sha256"]] = row["split"]
            det_box_by_sha[row["sha256"]] = [round(float(v), 2) for v in json.loads(row["bbox_xyxy"])]

    odo_ann_by_sha: Dict[str, Dict[str, Any]] = {}
    oa_p = ROOT / "training" / "odometer_annotations.json"
    if oa_p.is_file():
        oa = json.loads(oa_p.read_text(encoding="utf-8"))
        anns = oa.get("annotations", {})
        it = anns.values() if isinstance(anns, dict) else anns
        for rec in it:
            if isinstance(rec, dict) and rec.get("sha256"):
                odo_ann_by_sha[rec["sha256"]] = rec

    # Baseline detection outcomes from benchmarks/train_results (for stratification only, NEVER as GT!)
    det_status_by_sha: Dict[str, str] = {}
    tr_jsonl = ROOT / "benchmarks" / "train_results" / "results.jsonl"
    if tr_jsonl.is_file():
        for line in tr_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            det_status_by_sha[obj["sha256"]] = str(obj.get("det_status", "unknown"))

    # 2. Scan all 865 images in dataset/train/train
    items: List[Dict[str, Any]] = []
    dhashes: List[int] = []
    for p in sorted(TRAIN_DIR.glob("*.jpg")):
        sha = sha256_file(p)
        img = cv2.imread(str(p))
        if img is None:
            continue
        q = image_quality_tags(img)
        dhashes.append(dhash64(img))

        rec_g = gt_rec_by_sha.get(sha, {})
        rec_v = v31_by_sha.get(sha, {})
        rec_o = odo_ann_by_sha.get(sha, {})

        # Category priority: verified v31 -> approved detector -> reconciled hint -> annotator type
        cat = "unknown_odometer"
        dt_v = (rec_v.get("display_type") or "").strip()
        if dt_v.startswith("digital"):
            cat = "digital_odometer"
        elif dt_v.startswith("mechanical"):
            cat = "analog_odometer"
        elif (rec_g.get("approved_geometry") or []):
            dt_a = rec_g["approved_geometry"][0].get("display_type")
            cat = "digital_odometer" if dt_a == "digital" else ("analog_odometer" if dt_a == "mechanical" else cat)
        elif rec_g.get("category_hint") in ("digital", "mechanical"):
            cat = "digital_odometer" if rec_g["category_hint"] == "digital" else "analog_odometer"
        elif rec_o.get("meter_type") in ("digital", "mechanical"):
            cat = "digital_odometer" if rec_o["meter_type"] == "digital" else "analog_odometer"

        # Verified reading ONLY from reconciled/v31 human-verified sources!
        reading = ""
        verified = False
        readable = True
        ann_source = "unlabeled"
        notes = ""
        if rec_v.get("verified", "").strip() == "True" and rec_v.get("expected_text", "").strip():
            reading = rec_v["expected_text"].strip()
            verified = True
            readable = True
            ann_source = "verified_ground_truth.csv"
            notes = rec_v.get("notes", "")
        elif rec_g.get("status") == "verified_numeric" and rec_g.get("expected_reading") is not None:
            reading = str(rec_g.get("raw_digits") or rec_g["expected_reading"]).strip()
            verified = True
            readable = True
            ann_source = "ground_truth_reconciled.json"
        elif rec_v and rec_v.get("verified", "").strip() == "False":
            readable = False
            ann_source = "verified_ground_truth.csv_unreadable_or_partial"
            notes = rec_v.get("notes", "")

        bbox = det_box_by_sha.get(sha)
        if bbox is None and rec_o.get("approved") and rec_o.get("bbox_xyxy"):
            bbox = [round(float(v), 2) for v in rec_o["bbox_xyxy"]]

        items.append({
            "image": p.name,
            "rel_path": f"dataset/train/train/{p.name}",
            "sha256": sha,
            "category": cat,
            "reading": reading,
            "reading_type": "odometer",
            "verified": verified,
            "readable": readable if verified else None,
            "status": "verified" if verified else ("unreadable" if (rec_v and not verified) else "unlabeled"),
            "bbox": bbox,
            "annotation_source": ann_source,
            "notes": notes,
            "quality": q,
            "baseline_det_status": det_status_by_sha.get(sha, "unknown"),
            "locked_split": det_split_by_sha.get(sha, ""),
        })

    # 3. Union-Find near-duplicate dHash clustering (Hamming <= 4) so correlated photos stay in one split
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    near_dup_pairs = 0
    for i in range(n):
        hi = dhashes[i]
        for j in range(i + 1, n):
            if (hi ^ dhashes[j]).bit_count() <= 4:
                union(i, j)
                near_dup_pairs += 1

    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    # Assign disjoint 70/15/15 splits per connected component (honoring locked detector splits!)
    rng = random.Random(20261222)
    cluster_ids = list(clusters.keys())
    rng.shuffle(cluster_ids)
    targets = {"train": 0.70 * n, "val": 0.15 * n, "test": 0.15 * n}
    actual = {"train": 0, "val": 0, "test": 0}
    for cid in cluster_ids:
        idxs = clusters[cid]
        locked = {items[i]["locked_split"] for i in idxs if items[i]["locked_split"]}
        if len(locked) == 1:
            sp = next(iter(locked))
        elif "test" in locked:
            sp = "test"
        elif "val" in locked:
            sp = "val"
        elif "train" in locked:
            sp = "train"
        else:
            sp = max(targets, key=lambda k: targets[k] - actual[k])
        actual[sp] += len(idxs)
        for i in idxs:
            items[i]["split"] = sp
            items[i]["cluster_id"] = f"dhash_c{cid:04d}"

    # Verify zero cross-split SHA or near-dup leaks
    seen_sha_sp: Dict[str, str] = {}
    for it in items:
        s = it["sha256"]
        if s in seen_sha_sp and seen_sha_sp[s] != it["split"]:
            raise AssertionError(f"SHA leak on {it['image']}")
        seen_sha_sp[s] = it["split"]

    # 4. Build stratified 200-image manual review queue (unlabeled diverse samples across categories & conditions)
    # Quotas: 80 digital, 80 analog, 40 unknown (mix of day/night, blur/glare/portrait, det_ok/no_det, train/val/test!)
    unlabeled = [it for it in items if it["status"] == "unlabeled"]
    rng.shuffle(unlabeled)

    def pick_stratified(pool: List[Dict[str, Any]], quota: int) -> List[Dict[str, Any]]:
        # Round-robin across (split, lighting, det_ok) buckets so queue represents whole dataset
        buckets: Dict[Tuple[str, str, bool], List[Dict[str, Any]]] = defaultdict(list)
        for it in pool:
            qtags = it["quality"]["tags"]
            light = "night" if "night" in qtags else "day"
            det_ok = it["baseline_det_status"] == "success"
            buckets[(it["split"], light, det_ok)].append(it)
        keys = sorted(buckets.keys())
        chosen: List[Dict[str, Any]] = []
        while len(chosen) < quota and any(buckets[k] for k in keys):
            for k in keys:
                if buckets[k] and len(chosen) < quota:
                    chosen.append(buckets[k].pop())
        return chosen

    queue_items = (
        pick_stratified([x for x in unlabeled if x["category"] == "digital_odometer"], 80)
        + pick_stratified([x for x in unlabeled if x["category"] == "analog_odometer"], 80)
        + pick_stratified([x for x in unlabeled if x["category"] == "unknown_odometer"], 40)
    )
    # Include the exact requested JSON schema fields in clean export
    master_clean = [
        {
            "image": it["image"],
            "rel_path": it["rel_path"],
            "sha256": it["sha256"],
            "category": it["category"],
            "reading": it["reading"],
            "reading_type": it["reading_type"],
            "verified": it["verified"],
            "readable": it["readable"],
            "status": it["status"],
            "bbox": it["bbox"],
            "annotation_source": it["annotation_source"],
            "notes": it["notes"],
            "split": it["split"],
            "cluster_id": it["cluster_id"],
            "quality_tags": it["quality"]["tags"],
            "baseline_det_status": it["baseline_det_status"],
        }
        for it in items
    ]

    (OUT_DIR / "v1_reconciled_master.json").write_text(json.dumps(master_clean, indent=2), encoding="utf-8")
    csv_cols = [
        "image", "sha256", "category", "reading", "reading_type",
        "verified", "readable", "status", "bbox", "annotation_source",
        "split", "cluster_id", "quality_tags", "baseline_det_status", "notes",
    ]
    with (OUT_DIR / "v1_reconciled_master.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for r in master_clean:
            row = dict(r)
            row["bbox"] = json.dumps(r["bbox"]) if r["bbox"] else ""
            row["quality_tags"] = ",".join(r["quality_tags"])
            w.writerow(row)

    queue_clean = [
        {
            "image": it["image"],
            "rel_path": it["rel_path"],
            "sha256": it["sha256"],
            "category": it["category"],
            "reading": "",
            "reading_type": "odometer",
            "verified": False,
            "readable": None,
            "status": "pending",
            "bbox": it["bbox"],
            "annotation_source": "manual_review_queue",
            "notes": "",
            "split": it["split"],
            "quality_tags": it["quality"]["tags"],
            "baseline_det_status": it["baseline_det_status"],
        }
        for it in queue_items
    ]
    (OUT_DIR / "review_queue_200.json").write_text(json.dumps(queue_clean, indent=2), encoding="utf-8")
    with (OUT_DIR / "review_queue_200.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for r in queue_clean:
            row = dict(r)
            row["bbox"] = json.dumps(r["bbox"]) if r["bbox"] else ""
            row["cluster_id"] = ""
            row["quality_tags"] = ",".join(r["quality_tags"])
            w.writerow(row)

    stats = {
        "total_images": len(master_clean),
        "verified_count": sum(1 for r in master_clean if r["verified"]),
        "unreadable_flagged_count": sum(1 for r in master_clean if r["status"] == "unreadable"),
        "unlabeled_count": sum(1 for r in master_clean if r["status"] == "unlabeled"),
        "category_counts": dict(Counter(r["category"] for r in master_clean)),
        "split_counts": dict(Counter(r["split"] for r in master_clean)),
        "near_dup_dhash_pairs_le4": near_dup_pairs,
        "cluster_count": len(clusters),
        "review_queue_count": len(queue_clean),
        "review_queue_categories": dict(Counter(r["category"] for r in queue_clean)),
        "review_queue_splits": dict(Counter(r["split"] for r in queue_clean)),
        "sha256_cross_split_leaks": 0,
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
