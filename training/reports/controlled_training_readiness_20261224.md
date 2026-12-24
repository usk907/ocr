# Controlled Odometer Training Readiness Audit — 2026-12-24

## Decision

**Training and model promotion were not started.** The existing guarded feedback workflow reports 0 approved examples in its active review database and requires at least 50 total, 20 newly approved, 30 train, 10 validation and 10 holdout examples, plus human approval of duplicate groups. The approved detector dataset is a separate legacy set of 42 boxes (30/6/6) and does not satisfy those gates. The supplied checkpoint metadata is `{0: odometer_digits}`, while the existing guarded trainer requires exactly `{0: odometer_display}`; this is another preflight blocker that needs an explicit, reviewed class-mapping decision before training. No predictions or AI-proposed annotations were converted into ground truth.

## Hardware

- `.venv` is Python 3.14.7 with `torch 2.15.0+cpu`; CUDA is unavailable there.
- `.venv-gpu` is Python 3.11.9 but has no `torch` installed.
- `.venv-label` is Python 3.11.9 with `torch 2.11.0+cu128`; `torch.cuda.is_available()` is true. CUDA tensor operation succeeded on `cuda:0`, NVIDIA GeForce RTX 3050 Laptop GPU.
- One-image YOLO inference succeeded with `models/odometer_round3_best.pt` on `dataset/train/train/od19.jpg`, device 0, image size 640, confidence 0.15. Metadata: `{0: 'odometer_digits'}`. It returned one box `[300.16, 440.22, 347.49, 495.36]`.
- At check time `nvidia-smi` reported 4096 MiB total, 3965 MiB free. PyTorch reported about 3.23 GiB free of 4.00 GiB. A future trainer should start at batch 1, imgsz 640, workers 0, AMP disabled, and monitor allocated/reserved memory. The existing feedback workflow dynamically selected batch 2; use batch 1 initially for lower OOM risk.

## Dataset and label inventory

| Source | Records | Verified meaning |
|---|---:|---|
| `dataset/train/train` | 865 supported images | Exact current V3 full-run input inventory; no mileage labels implied |
| `training/odometer_manifest.csv` | 878 rows | All `label_status=unlabeled`; 342 mechanical, 325 digital, 211 uncertain; records the earlier larger inventory |
| `training/odometer_annotations.json` | 877 | 1 approved record and 876 `ai_pp_ocrv6` proposals (701 pending, 175 needs manual box); proposals are not ground truth |
| `training/annotations/detector_annotations.json` | 192 | 42 approved human boxes, 102 suggestions pending, 47 unannotated, 1 skipped |
| `training/detector_dataset/export_manifest.csv` | 42 approved boxes | Split-safe internal set: train 30, val 6, test 6; 35 mechanical and 7 digital |
| `training/detector_dataset_v2/export_manifest.csv` | 144 | 42 internal approved, 1 additional approved but unknown type, 101 external dataset boxes; train 117, val 6, test 6, ext_val 15 |
| `training/display_alignment/.../corner_review/annotations.json` | 43 | 9 corner reviews approved, 1 pending, 33 unlabeled; pilot review not approved (`pilot_review_approved=false`) |
| `benchmarks/failed_odometer_batch_22/diagnostic.csv` | 22 | 0 approved mileage labels; all split metadata unknown; proposals remain unverified |
| Live `dataset/train/auto_labels/reviewed/review.sqlite3` | 0 approved | Read-only `feedback.py cycle --dry-run` result; no eligible examples in this guarded workflow |

The 42 approved detector boxes can support a small localization experiment only after the split concern is resolved and enough mechanically and digitally diverse reviewed examples are added. They cannot support a claim of mileage OCR accuracy. The 179 approved recognition crops listed in `benchmarks/failed_odometer_batch_22/approved_recognition_manifest.csv` are text-recognition evidence, not detector boxes, and none labels the 22 failure images.

## Split and duplicate audit

- The 42-image internal detector manifest has no exact SHA-256 duplicates crossing splits and no declared `split_group` crossing train/val/test.
- A rotation-normalized dHash screen (64-bit, Hamming distance <=6) found one possible cross-split near-duplicate pair: `odo_0105.jpg` (val) and `odo_0777.jpg` (train), distance 6. This is a review signal, not proof of duplication. Inspect this pair and group related captures before using the split for promotion decisions.
- The 144-image V2 export has 0 cross-split exact SHA duplicates. Its external data is explicitly separated into `ext_val`, but that does not remedy the small internal holdout or make external labels independently verified in this project.
- `training/odometer_manifest.csv` has no train/val/test assignment. The full 865-image V3 run is not a validation or holdout split.
- The failure archive has no split metadata. Keep all 22 images as a regression-only set until labels are approved; do not move them into training while evaluating on them.

## Existing V3 and failure evidence

- Saved V3 evaluation (`benchmarks/v3_full_only_20261224/summary.json`): 865 images; 678 valid-format readings (78.4% coverage); 783/865 review required (90.5%); mean 168.79 ms, P95 227.61 ms. Verified accuracy is null because approved mileage labels were not supplied.
- The 22-image diagnostic report records 22 candidates, 3 confirmations, 0 accepted readings, and 19 retake decisions. No exact mileage accuracy or false-acceptance rate can be calculated for those 22 because their approved ground truth count is 0.
- Recorded evidence-level causes among the top candidates: identity unsupported 17/22, mechanical precision unverified 16/22, unresolved candidate conflict 10/22, display unsupported 5/22, trip candidates present 3/22, decimal ambiguity 1/22. These are rejection predicates, not reviewer-verified cause labels.
- Existing `benchmarks/failed_odometer_batch_22/review_contact_sheet.jpg` and `orientation_contact_sheet.jpg` provide the human review visual queue. Per-image crops/overlays and candidate evidence are in `review_crops/`, `overlays/`, `review_queue.json`, and `diagnostic.csv`.
- Existing separate verified replay of 21 images reports exact candidate matches 5/21 baseline and 6/21 with two optional API flags. It is not a detector fine-tuning comparison and does not evaluate a new checkpoint.

## Training gate and workflow

Read-only dry-run command executed:

```powershell
.\.venv-label\Scripts\python.exe experiments\display_alignment\feedback.py cycle --dry-run --run dataset\train\auto_labels --trainable models\odometer_round3_best.pt
```

It did not create a cycle or modify annotations. Result: 0 approved, 0 new; blockers were the 50/20/30/10/10 minima, missing human-approved duplicate grouping, and no group approval event. The script's downstream training path uses only reviewer-approved box decisions, freezes a holdout, writes unique versioned outputs, compares per-image IoU/recall/precision/oversize behavior, and promotes only on explicit gates. Keep this workflow as the training entry point after label review.

Existing proposal workflow: `experiments/display_alignment/auto_label.py` generates unapproved proposals; `experiments/display_alignment/box_review.py` handles display-box review; `experiments/display_alignment/corner_labeler.py` handles corner ordering where rectification is needed. Do not set proposal status to approved programmatically.

## Proposed next controlled experiment

1. Review the existing 102 pending detector suggestions and add manually drawn boxes through the existing UI; include unreadable/no-display decisions explicitly. Keep proposals and approved annotations separate.
2. Review the 33 unlabeled corner items and the 1 pending item only where perspective rectification is required. The 9 already approved corner reviews do not count as new detector boxes unless their source annotations are separately approved in the detector ledger.
3. Add enough new reviewed examples to satisfy the guarded workflow's 50 total, 20 new, 30 train, 10 validation and 10 holdout minima. Ensure both display types and difficult conditions occur across train/validation/holdout. Review the dHash-near pair and group duplicates before freezing splits.
4. Keep the 22 failed images in a regression-only manifest and obtain actual human readings separately. Preserve all leading zeros/decimals as strings. Do not train on those images while using them for regression.
5. Run at most three versioned configurations after the guard passes, all from a copy of the existing detector checkpoint: (A) LR 0.001, 640px, batch 1, conservative geometric/photometric augment; (B) LR 0.0005, 640px, batch 1; (C) LR 0.0005, 512px, batch 2 only if memory is stable. Seed, split, parent checkpoint hash and augmentation config must be captured per run. Use early stopping and save each run under a unique version directory.
6. Compare on the same frozen human-approved holdout. Require no regressions in recall/precision, mAP50 and per-image localization completeness; reject on any critical-case regression. Separately compare OCR exact match/CER only on human-approved mileage labels. A lower training loss or larger candidate coverage is not an acceptance criterion.
7. Never train `weights.pt` without verified digit-level labels. Keep the current display detector and all prior benchmark outputs unchanged; promotion remains local and reversible.

## Promotion decision

**No candidate trained or promoted.** Current training blocker is insufficient eligible feedback labels for the guarded loop (0 approved in its active database) and a tiny/imbalanced separate box set (42 total, only 7 digital, 6 internal holdout) with one possible near-duplicate split pair. Model quality changes and GPU memory during training are therefore not measured. The original checkpoints remain the only available models.

