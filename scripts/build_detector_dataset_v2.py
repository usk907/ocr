"""Build clean, leak-free single-class detector dataset v2 without touching originals or v1 splits.

Sources:
  - Internal human-approved tight boxes (42 unique: 35 mech, 7 dig) from training/detector_dataset/
    (keeps exact train=30, val=6, test=6 group-safe holdout split intact).
  - External MIT-licensed Odometer_Detection boxes (deduped by SHA-256; train->train, val->ext_val).
    Never enters internal val or internal test splits.
  - Note: training/odometer_annotations.json has 1 extra approved box (odo_0796.jpg) recorded in
    provenance as excluded_pending_type_check or optionally included in train only if verified.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2

ROOT = Path(__file__).resolve().parents[1]
V1_DIR = ROOT / "training" / "detector_dataset"
EXT_DIR = ROOT / "training" / "external_datasets" / "Odometer_Detection" / "odometer_dataset"
OUT_DIR = ROOT / "training" / "detector_dataset_v2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64(img) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def xyxy_to_yolo(b: List[float], w: int, h: int) -> Tuple[float, float, float, float]:
    cx = max(0.0, min(1.0, (b[0] + b[2]) / (2.0 * w)))
    cy = max(0.0, min(1.0, (b[1] + b[3]) / (2.0 * h)))
    bw = max(0.0, min(1.0, (b[2] - b[0]) / float(w)))
    bh = max(0.0, min(1.0, (b[3] - b[1]) / float(h)))
    return cx, cy, bw, bh


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    splits = ("train", "val", "test", "ext_val")
    for sp in splits:
        (OUT_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, object]] = []
    seen_sha: Dict[str, str] = {}
    split_dhashes: Dict[str, List[Tuple[str, int]]] = {s: [] for s in splits}
    excluded_dups: List[Dict[str, str]] = []
    bad_records: List[Dict[str, str]] = []

    # 1. Internal human-approved 42 boxes (exact split preservation -> zero leakage)
    v1_rows = list(csv.DictReader((V1_DIR / "export_manifest.csv").open("r", encoding="utf-8")))
    for r in v1_rows:
        sp = r["split"]
        src_img = V1_DIR / "images" / sp / r["file"]
        if not src_img.is_file():
            bad_records.append({"source": "internal_v1", "file": r["file"], "reason": "missing_image"})
            continue
        sha = sha256_file(src_img)
        if sha != r["sha256"]:
            bad_records.append({"source": "internal_v1", "file": r["file"], "reason": "sha_mismatch"})
            continue
        im = cv2.imread(str(src_img))
        if im is None:
            bad_records.append({"source": "internal_v1", "file": r["file"], "reason": "unreadable"})
            continue
        h, w = im.shape[:2]
        bbox = [float(v) for v in json.loads(r["bbox_xyxy"])]
        if not (0 <= bbox[0] < bbox[2] <= w and 0 <= bbox[1] < bbox[3] <= h):
            bad_records.append({"source": "internal_v1", "file": r["file"], "reason": "oob_bbox"})
            continue
        cx, cy, bw, bh = xyxy_to_yolo(bbox, w, h)
        dst_name = f"int_{r['file']}"
        shutil.copy2(src_img, OUT_DIR / "images" / sp / dst_name)
        (OUT_DIR / "labels" / sp / (Path(dst_name).stem + ".txt")).write_text(
            f"0 {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}\n", encoding="ascii"
        )
        seen_sha[sha] = sp
        split_dhashes[sp].append((dst_name, dhash64(im)))
        manifest.append({
            "file": dst_name,
            "orig_file": r["file"],
            "source": "internal_human_approved",
            "license": "project_internal",
            "split": sp,
            "split_group": r["split_group"],
            "display_type": r["class_name"],
            "sha256": sha,
            "width": w,
            "height": h,
            "bbox_xyxy": json.dumps([round(v, 2) for v in bbox]),
            "approved_by_human": True,
        })

    # 2. Check extra approved box in training/odometer_annotations.json (odo_0796.jpg) -> train only if distinct
    odo_ann_p = ROOT / "training" / "odometer_annotations.json"
    extra_approved = []
    if odo_ann_p.is_file():
        oa = json.loads(odo_ann_p.read_text(encoding="utf-8"))
        anns = oa.get("annotations", [])
        ann_iter = anns.values() if isinstance(anns, dict) else anns
        for rec in ann_iter:
            if not isinstance(rec, dict):
                continue
            if rec.get("approved") and rec.get("bbox_xyxy"):
                sha = rec.get("sha256")
                if sha and sha not in seen_sha:
                    img_p = Path(rec["image"])
                    if img_p.is_file() and sha256_file(img_p) == sha:
                        im = cv2.imread(str(img_p))
                        if im is not None:
                            h, w = im.shape[:2]
                            bbox = [float(v) for v in rec["bbox_xyxy"]]
                            if 0 <= bbox[0] < bbox[2] <= w and 0 <= bbox[1] < bbox[3] <= h:
                                extra_approved.append((img_p, sha, w, h, bbox, rec.get("meter_type", "unknown")))
    for img_p, sha, w, h, bbox, mtype in extra_approved:
        sp = "train"
        dst_name = f"int_extra_{img_p.name}"
        cx, cy, bw, bh = xyxy_to_yolo(bbox, w, h)
        shutil.copy2(img_p, OUT_DIR / "images" / sp / dst_name)
        (OUT_DIR / "labels" / sp / (Path(dst_name).stem + ".txt")).write_text(
            f"0 {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}\n", encoding="ascii"
        )
        seen_sha[sha] = sp
        im = cv2.imread(str(img_p))
        split_dhashes[sp].append((dst_name, dhash64(im)))
        manifest.append({
            "file": dst_name,
            "orig_file": img_p.name,
            "source": "internal_annotator_approved",
            "license": "project_internal",
            "split": sp,
            "split_group": f"sha256_{sha[:16]}",
            "display_type": mtype,
            "sha256": sha,
            "width": w,
            "height": h,
            "bbox_xyxy": json.dumps([round(v, 2) for v in bbox]),
            "approved_by_human": True,
        })

    # 3. External MIT-licensed Odometer_Detection dataset (deduped by SHA-256)
    for ext_sp, dst_sp in (("train", "train"), ("val", "ext_val")):
        img_dir = EXT_DIR / "images" / ext_sp
        lab_dir = EXT_DIR / "YOLO_Labels" / ext_sp
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.is_file():
                continue
            lab_p = lab_dir / (img_p.stem + ".txt")
            if not lab_p.is_file():
                bad_records.append({"source": f"ext_{ext_sp}", "file": img_p.name, "reason": "missing_label"})
                continue
            sha = sha256_file(img_p)
            if sha in seen_sha:
                excluded_dups.append({"file": img_p.name, "orig_split": ext_sp, "kept_in_split": seen_sha[sha], "sha256": sha})
                continue
            lines = [l.strip() for l in lab_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            clean_lines = []
            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    bad_records.append({"source": f"ext_{ext_sp}", "file": img_p.name, "reason": "malformed_yolo"})
                    continue
                _, cx, cy, bw, bh = parts
                vals = list(map(float, (cx, cy, bw, bh)))
                if 0 <= vals[0] <= 1 and 0 <= vals[1] <= 1 and 0 < vals[2] <= 1 and 0 < vals[3] <= 1:
                    clean_lines.append(f"0 {vals[0]:.8f} {vals[1]:.8f} {vals[2]:.8f} {vals[3]:.8f}")
            if not clean_lines:
                bad_records.append({"source": f"ext_{ext_sp}", "file": img_p.name, "reason": "no_valid_box"})
                continue
            im = cv2.imread(str(img_p))
            if im is None:
                bad_records.append({"source": f"ext_{ext_sp}", "file": img_p.name, "reason": "unreadable"})
                continue
            h, w = im.shape[:2]
            dst_name = f"ext_{img_p.name}"
            shutil.copy2(img_p, OUT_DIR / "images" / dst_sp / dst_name)
            (OUT_DIR / "labels" / dst_sp / (Path(dst_name).stem + ".txt")).write_text(
                "\n".join(clean_lines) + "\n", encoding="ascii"
            )
            seen_sha[sha] = dst_sp
            split_dhashes[dst_sp].append((dst_name, dhash64(im)))
            vals = list(map(float, clean_lines[0].split()[1:]))
            bbox = [(vals[0] - vals[2] / 2) * w, (vals[1] - vals[3] / 2) * h,
                    (vals[0] + vals[2] / 2) * w, (vals[1] + vals[3] / 2) * h]
            manifest.append({
                "file": dst_name,
                "orig_file": img_p.name,
                "source": "external_mit_odometer_detection",
                "license": "MIT",
                "split": dst_sp,
                "split_group": f"ext_{sha[:16]}",
                "display_type": "external_odometer_mostly_digital",
                "sha256": sha,
                "width": w,
                "height": h,
                "bbox_xyxy": json.dumps([round(v, 2) for v in bbox]),
                "approved_by_human": False,
            })

    # 4. Cross-split leakage audit (exact SHA-256 + near-dup dHash Hamming <= 4)
    near_dups = []
    split_keys = list(splits)
    for i in range(len(split_keys)):
        for j in range(i + 1, len(split_keys)):
            sa, sb = split_keys[i], split_keys[j]
            for fa, ha in split_dhashes[sa]:
                for fb, hb in split_dhashes[sb]:
                    dist = (ha ^ hb).bit_count()
                    if dist <= 4:
                        near_dups.append({"split_a": sa, "file_a": fa, "split_b": sb, "file_b": fb, "hamming": dist})

    # Check exact SHA across splits
    sha_map: Dict[str, Set[str]] = {}
    for r in manifest:
        sha_map.setdefault(str(r["sha256"]), set()).add(str(r["split"]))
    sha_leaks = [k for k, v in sha_map.items() if len(v) > 1]

    # Write data.yaml (val=internal val for checkpoint selection; ext_val & test evaluated explicitly!)
    (OUT_DIR / "data.yaml").write_text(
        f"path: {OUT_DIR.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: odometer_display\n",
        encoding="utf-8",
    )
    (OUT_DIR / "data_ext_eval.yaml").write_text(
        f"path: {OUT_DIR.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/ext_val\n"
        "names:\n"
        "  0: odometer_display\n",
        encoding="utf-8",
    )

    with (OUT_DIR / "export_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    split_counts = dict(Counter(str(r["split"]) for r in manifest))
    source_by_split = {f"{s}:{src}": c for (s, src), c in sorted(Counter((str(r["split"]), str(r["source"])) for r in manifest).items())}
    type_by_split = {f"{s}:{t}": c for (s, t), c in sorted(Counter((str(r["split"]), str(r["display_type"])) for r in manifest).items())}
    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "single_class": {"0": "odometer_display"},
        "total_unique_images": len(manifest),
        "split_counts": split_counts,
        "source_by_split": source_by_split,
        "type_by_split": type_by_split,
        "excluded_duplicates_count": len(excluded_dups),
        "bad_records_count": len(bad_records),
        "sha256_cross_split_leaks": len(sha_leaks),
        "near_dup_dhash_le4_cross_split": near_dups,
        "excluded_duplicates": excluded_dups,
        "bad_records": bad_records,
        "notes": [
            "Preserves original training/detector_dataset/ splits unchanged.",
            "External MIT images NEVER enter internal val or internal test.",
            "External images marked approved_by_human=False (sourced from MIT GitHub repo).",
        ],
    }
    (OUT_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({k: provenance[k] for k in ("total_unique_images", "split_counts", "source_by_split", "excluded_duplicates_count", "bad_records_count", "sha256_cross_split_leaks")}, indent=2))
    print(f"near_dup_dhash_le4_cross_split={len(near_dups)}")


if __name__ == "__main__":
    main()
