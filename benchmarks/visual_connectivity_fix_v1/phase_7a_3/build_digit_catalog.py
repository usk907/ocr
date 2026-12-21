"""Build the real-template catalog from manually annotated localized crops.

Run from the project root using the existing Python environment. The annotation
CSV contains a source photo, reviewed window, one box as fractions of that
window, a manually transcribed digit, and a review status. No OCR is called.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2


def build_catalog(annotations, enrollments, output):
    def rows(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    crops = output / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    source_groups = {}
    for enrollment in rows(enrollments):
        photo = Path(enrollment["source"])
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        source_groups[digest] = sorted(set(enrollment["groups"].split("|")))

    seen = set()
    templates = []
    for row in rows(annotations):
        name = row["id"]
        if name in seen or not name.isascii() or not name.replace("_", "").isalnum():
            raise ValueError(f"Invalid or duplicate annotation ID: {name}")
        seen.add(name)
        digest = hashlib.sha256(Path(row["source"]).read_bytes()).hexdigest()
        if digest not in source_groups:
            raise ValueError(f"Missing enrollment for {name}")
        image = cv2.imread(row["window"], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Missing annotation window for {name}")
        h, w = image.shape
        left, top, right, bottom = (float(row[key]) for key in ("left", "top", "right", "bottom"))
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"Invalid fractional box for {name}")
        crop = image[round(h * top):round(h * bottom), round(w * left):round(w * right)]
        if max(crop.shape) > 160:
            scale = 160 / max(crop.shape)
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        filename = name + ".png"
        if not cv2.imwrite(str(crops / filename), crop):
            raise ValueError(f"Could not save crop for {name}")
        templates.append({key: row[key] for key in ("digit", "family", "polarity", "label_status")}
                         | {"crop": filename, "source_sha256": digest})
    (output / "manifest.json").write_text(json.dumps({"source_groups": source_groups,
                                                      "templates": templates}, indent=2) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("enrollments", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_catalog(args.annotations, args.enrollments, args.output)

