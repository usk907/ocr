#!/usr/bin/env python3
"""Create leakage-resistant group splits from a labeled image manifest."""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def split_rows(rows: list[dict[str, str]], seed: int = 20261216,
               ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)) -> dict[str, list[dict[str, str]]]:
    if not rows:
        raise ValueError("Input manifest is empty")
    if any(not row.get("group_id", "").strip() for row in rows):
        raise ValueError("Every sample must have a non-empty group_id (meter/session/family) to prevent leakage")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    keys = list(groups)
    if len(keys) < 3:
        raise ValueError("At least three independent groups are required for train/validation/test splits")
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_test = max(1, round(len(keys) * ratios[2]))
    n_val = max(1, round(len(keys) * ratios[1]))
    while n_test + n_val >= len(keys):
        if n_test >= n_val:
            n_test -= 1
        else:
            n_val -= 1
    assignment = {key: "test" for key in keys[:n_test]}
    assignment.update({key: "validation" for key in keys[n_test:n_test + n_val]})
    assignment.update({key: "train" for key in keys[n_test + n_val:]})
    result = {name: [] for name in ("train", "validation", "test")}
    for row in rows:
        copy = dict(row)
        copy["split"] = assignment[row["group_id"]]
        result[copy["split"]].append(copy)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    split = split_rows(rows, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in split.items():
        path = args.output_dir / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(subset[0]))
            writer.writeheader()
            writer.writerows(subset)
        print(f"{name}: {len(subset)} samples -> {path}")


if __name__ == "__main__":
    main()
