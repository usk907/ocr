# Modified files

- [analysis/reliability.py](../../analysis/reliability.py) adds parent and scale conflict safeguards plus the optional bounded crop confirmation and selection path.
- [analysis/supporting_wheels.py](../../analysis/supporting_wheels.py) is a new adapter for the existing VisionState v3 weights. It verifies the artifact hash, uses two ONNX inference threads, caches results per request and isolates model errors.
- [tests/test_urgent_ocr_fix.py](../../tests/test_urgent_ocr_fix.py) adds thirteen focused regression tests.

The feature reuses the existing rectification, parser, decimal detector and adaptive segmentation. It confirms eligible longer candidates on an upright crop. Mechanical support can favor an existing candidate only after bounded supporting recognition. Decimal placement continues to use the existing image-based detector.

Original reliability.py and its SHA-256 are under backups/urgent_ocr_20261216_150347/. The exact source diff is [source_changes.patch](source_changes.patch). The source manifest is [source_hashes.csv](source_hashes.csv).

The interrupted Phase 7A.3C task created a separate backup and empty output directory before urgent work began.

