# Initial odometer detector preparation and validation

Updated: 2026-12-17

## Import and approval state

- AI proposals imported from `ai_visual_annotations/annotations.json` and `ai_visual_annotations/detector_annotations.json`: 103. The two source files agreed on filename, SHA-256, box, and class for every imported proposal.
- Original dimensions, source hashes, and all 103 original-coordinate boxes validated: pass; zero errors.
- Existing detector workspace entries preserved: 100. Workspace now has 192 entries after adding 92 unmatched proposal images.
- Existing human-approved annotations preserved: 42. Five imported AI proposals collide with approved workspace images and are locked/protected. None of the imported proposals was approved.
- Review queue: 103 entries (98 pending, 5 already-approved protected entries). Type hints: 50 mechanical, 53 digital. No reading transcription is required.
- Semantic preview review: all 103 marked previews were inspected in seven contact sheets. No proposal was changed based on this review; three are flagged for human verification in `annotations/uncertain_detector_proposals.csv`. Contact sheets are under `reports/detector_import_review/`.

### Flagged proposals

- `odo_0186.jpg`: rotated, low-contrast display; verify the full digit sequence and box boundary.
- `odo_0385.jpg`: small angled, partly obscured display; verify sequence coverage.
- `odo_0704.jpg`: rotated display; verify that the complete total-distance sequence is enclosed.

These are uncertain rather than confirmed failures. Human review remains required for every provisional box.

## Duplicate and correlated photographs

- Corpus: 878 files, 877 unique SHA-256 values; one exact duplicate pair (`od12.jpg`, `od12 - Copy.jpg`).
- Visually confirmed same-vehicle group: `odo_0309.jpg`, `odo_0706.jpg`; both are kept in the same split.
- Conservative visual-similarity group: `odo_0108.jpg`, `odo_0505.jpg`; they have similar dashboard appearance, but vehicle identity is unconfirmed.
- Metadata cannot identify every vehicle/session relationship. Groups are recorded in `manifests/correlated_visual_groups.json`; use this manifest to add any further same-vehicle links found during review.

## Reconciliation of unboxed/deferred counts

The AI annotation progress file reported 775 images without boxes but only 772 deferred records. The old deferred list contained one image that now has a box (`odo_0612.jpg`) and omitted four unboxed early failures (`od11.jpg`, `od19.jpg`, `od24.jpg`, `od31.jpg`). Progress was reconciled: all 775 unboxed images are now in the deferred queue, and no annotation pass was repeated.

## Current approved-only YOLO export

The workspace already contained 42 human-approved annotations. The export script includes only those boxes; the 103 imported AI proposals are excluded until approved.

- Approved source images: 42 (35 mechanical, 7 digital).
- Split: 30 train, 6 validation, 6 internal test.
- Per-split classes: train 25 mechanical / 5 digital; validation 5 / 1; test 5 / 1.
- Group count: 41; exact and correlated groups do not cross splits.
- Export validation: image/label pairs, YOLO normalized boxes, class IDs, hashes, dimensions, and group leakage passed.
- The test split comes from this corpus and is not an independently collected external evaluation set.

The final Colab ZIP was not generated because 98 proposals remain pending human disposition. The packaging script refuses unresolved queues or empty splits.

## Files

- `annotations/detector_annotations.json`: merged workspace (existing approvals protected).
- `annotations/detector_review_queue.json`: dedicated 103-proposal queue.
- `annotations/ai_visual_import_manifest.csv`: match/import provenance for all 103.
- `annotations/uncertain_detector_proposals.csv`: human-review flags.
- `annotation_tool/detector.html`, `detector_serve.py`: autosaving review UI.
- `detector_dataset/`: current approved-only YOLO export.
- `colab/train_odometer_detector.ipynb`: GPU training notebook; no training was run.
- `annotation_tool/propose_remaining.py`: model-assisted proposal script; future proposals remain provisional.

No RapidOCR, local training, production OCR, Java, or AWS changes were made. Original images were not modified.
