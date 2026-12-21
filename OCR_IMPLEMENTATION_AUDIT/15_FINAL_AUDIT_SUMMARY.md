# Audit findings

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

```json
{
  "files_enumerated": 52524,
  "text_files_machine_inspected": 1285,
  "python_files_ast_inspected": 267,
  "structural_inventory_rows": 25069,
  "categories": {
    "API": 157,
    "DIG": 85,
    "FAL": 874,
    "LOC": 3089,
    "MEC": 1016,
    "NUM": 1524,
    "PER": 585,
    "PRE": 1065,
    "REC": 486,
    "ROT": 1174,
    "SCR": 2256,
    "VAL": 12758
  },
  "statuses": {
    "Active service module; individual branch reachability conditional": 2039,
    "Optional/experimental; caller and environment gate apply": 1964,
    "Legacy snapshot; runtime reachability unverified": 11645,
    "Test/benchmark; not service entry point": 7979,
    "Experimental/training; not service entry point": 1442
  },
  "parse_errors": []
}
```

Most reusable components are source-coordinate provenance, cardinal orientation trials with semantic evidence, perspective crop rectification, ODO/TRIP/clock/speed exclusions, mechanical decimal-wheel analysis, family-aware agreement and conflict/review ceilings. Default RapidOCR is responsible for recognition in available API source; successful-image attribution needs labeled traces and cannot be inferred from model presence.

Material API finding: neither endpoint directly implements {imageUrl,odometer,confidenceLevel,satisfied}. Default returns extractedData.odometer plus status/redoRequired; V2 uses its own formatter. Confidence is a 0–1 heuristic decimal; no satisfied field is established. Java compatibility cannot be verified without Java DTO/controller/adapter source. candidateParameters can retain a tentative value after extractedData is cleared; clients must obey status/review policy. /analyze high-confidence trip data can yield success without an accepted odometer; success must not be mapped blindly to satisfied=true.

Duplicate/conflicting policies: .90/.70 levels repeat across parser/validation/pipeline; default unit km versus V2 unknown; default family-based ranking versus V2 pass-based scoring; multiple rectification implementations with differing padding/provenance; backup versions must not be combined with current rules. main.make_center_dial_zoom and run_ocr parser-generic paths need caller-specific reachability review; no whole-program dead-code proof is claimed. Checkpoint/snapshot status is provisional when not imported.

Limitations: no Git metadata; no live environment/launch verification; no new inference/tests/latency runs; automated exhaustive indexing does not establish semantic review of every experimental/backup branch. Third-party internals are not fully audited. No claim of completeness of independently reviewed behavioral rules is made. Exact typical pass counts, model-by-image responsibility and installed runtime providers require controlled runtime traces. No production changes were implemented.

Recommended proposal, not implemented: image decode/native source → bounded cardinal orientation proposals → YOLO26n candidate boxes with invertible source transforms → padded crop and geometry-based rectification → OpenOCR raw/enhanced crops → existing semantic exclusions/ODO-TRIP/unit association → candidate grouping with family-aware agreement → mechanical decimal verification and optional validated wheel model → conflict/completeness confidence ceilings → existing endpoint serializer. Keep both existing API policies explicit; use a backend adapter only after confirming Java contract. Avoid selecting orientation or identity by detector score alone.

Evaluate detector threshold/box padding with recognition exact-match and false-accept rate, including upside-down displays, speed ticks, clocks, trip and undecodable images. Hold out visual-correlated groups, not only filenames. Calibrate confidence on a held-out labeled set. Add shadow comparison before any accepted-reading replacement. Preserve diagnostic candidates separately from accepted values.

YOLO26n-OBB necessity is unproven. Existing minAreaRect, affine and quadrilateral perspective correction can address tilted text when a usable candidate exists. Axis-aligned boxes need padding to avoid cutting tilted digits; OBB may help tight angled localization but does not solve 180° ambiguity, semantic identity or missed detection by itself. Run a controlled AABB+rectification versus OBB experiment on the same difficult images before deciding. No replacement of the working path is justified solely by supplied detector mAP.


Installed default OCR models are PP-OCRv6 small detection/recognition; bundled0/180 classifier is disabled in main OCR calls. Both nested repositories are clean; neither versions the root implementation. See reports05/08/09/11 supplements for detailed dependency, optional recovery and historical evidence. Remaining manual semantic review is explicitly disclosed; structural counts must not be presented as independently verified production business-rule totals.
