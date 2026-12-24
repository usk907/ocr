# Human feedback and isolated detector fine-tuning

The active model applies only to the local box-review candidate generator. Promotion never changes the production API, its detector path, OCR weights or thresholds. There is no automatic label approval or merge step.

Current setup inspection: class 0 of the production `runs/odo_detector/weights/best.onnx` is `odometer_display`, fixed 640 input. This is different from the separate two-class mechanical/digital training export. The installed stack is Ultralytics 8.4.231 and PyTorch 2.15.0+cpu. NVIDIA reports a 4 GB RTX 3050, but this PyTorch build cannot use CUDA. CPU batch size defaults to 1. If a CUDA build is installed later, the cycle queries actual free memory and chooses conservative batch 1/2/4; OOM still means a failed run, never promotion. No trainable detector `.pt` was found. ONNX cannot be fine-tuned, and downloads are disabled. Supply an existing compatible local `.pt` only when available; no checkpoint has been fabricated or trained.

## Review and resume

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\box_review.py
.\.venv\Scripts\python.exe -B experiments\display_alignment\feedback.py status
```

All 865 originals remain in the queue. Orange boxes and confidences are suggestions. Draw/resize/move a tight display-window box, enter a reviewer name, explicitly confirm the visible boundaries and save with A. Unchanged accepted suggestions are `approved`; edited boxes are `corrected`. U = uncertain, X = no display, S = skip. None of these three produces a positive training label. Next/Previous, zoom, magnifier, undo and close/resume remain available. Saved decisions include source path/hash, original prediction, actually shown prediction, model version/checkpoint hash, final box, reviewer, timestamp and status. SQLite `audit` retains before/after changes. The displayed active model can differ from the model actually shown if a cycle finishes while you are editing; the saved decision records the shown version.

## Freeze duplicate-safe splits

```powershell
# Run once; refuses to overwrite an existing plan
.\.venv\Scripts\python.exe -B experiments\display_alignment\feedback.py prepare-groups
```

Inspect `auto_labels/reviewed/feedback/split_groups.json`. The prepared plan uses exact SHA, perceptual similarity across cardinal rotations, and existing project correlation groups across the entire source pool. It assigns each group deterministically to train/validation/holdout (60/20/20 hash buckets, not exact image proportions). Perceptual grouping is a candidate rule and cannot prove all scene/vehicle relationships. Before approval, merge related groups that the rule missed and ensure every member shares the same assignment; preserve known duplicate/correlation components. Also exclude any image or related group already used to train the supplied starting checkpoint from holdout. If its training provenance is unavailable, do not claim independent unseen-image performance. Group approval is a human assertion of these checks.

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\feedback.py approve-groups --reviewer "Your name"
```

Grouping changes invalidate its recorded approval hash. Once the first eligible cycle freezes `fixed_holdout.json`, do not edit groups or holdout labels. A holdout correction/retraction blocks later cycles; it requires a separately reviewed experiment. Held-out groups never enter train or early-stopping validation. Additional approvals in held-out groups stay excluded from training and do not silently expand the fixed metric set.

## Run a feedback cycle

```powershell
# Read-only inspection: no files or database writes
.\.venv\Scripts\python.exe -B experiments\display_alignment\feedback.py cycle --dry-run

# When reviewed data and a compatible existing local checkpoint are available:
.\.venv\Scripts\python.exe -B experiments\display_alignment\feedback.py cycle --trainable "C:\path\to\existing_detector.pt"
```

Defaults require 50 approved/corrected examples, at least 30 training, 10 validation, 10 holdout, and 20 newly approved **training** images since the active model's training snapshot. These are configurable via `--min-approved`, `--min-train`, `--min-val`, `--min-holdout`, `--batch-new`. A dry run reports blockers and hardware; an ordinary blocked cycle saves a versioned plan and leaves the active model unchanged. Retraining is an explicit command after a batch, not a background job. Later cycles can use the active promoted model's saved trainable `.pt` automatically. If explicitly supplying another `.pt`, check its provenance against the holdout first.

Training uses only SQLite decisions with approved/corrected status, reviewer approval and boundary confirmation. Unreviewed candidate files and exported provisional YOLO labels are never read as gold. The cycle exports copies of reviewed training and validation images/labels into its own timestamped dataset. It keeps a reviewed-gold manifest, source hashes, trainable checkpoint hash, settings, checkpoints and Ultralytics logs. Settings use 640 input, 30 epochs by default (`--epochs`), seed 7319, workers 0, AMP off, no flips/mosaic, and modest rotation. Optional missing packages/assets cause failure instead of downloading. A source/hash mismatch, training/export failure, or changed reviewed gold cancels promotion.

## Evaluation and promotion

Both current and proposed ONNX checkpoints are evaluated through the existing production `DisplayDetector` preprocessing, 640 input, NMS 0.45, detection threshold 0.35 (retain candidates from 0.10). For each held-out approved positive, report top-box IoU with misses counted as zero; recall at IoU ≥0.5; precision with extra detections as false positives; and the fraction of boxes with area >2× human truth. This is box evaluation, not OCR accuracy. Positive-only holdout precision does not demonstrate background/no-display reliability, so it never enables automatic approval.

Default promotion requires mean IoU gain ≥0.01, no precision/recall/oversize-rate regression, no per-image IoU drop >0.02, and no new per-image oversize failure. Configure gain/drop before evaluation with `--min-gain`/`--max-drop`. These thresholds measure specific quality aspects, not a guarantee of every semantic boundary. Keep a separate untouched external test set for final claims; repeated model selection on this fixed holdout is not an independent final test.

After a passing comparison, the tool regenerates suggestions only for images without any saved review decision. This includes excluding skipped, uncertain and no-display images. Publication rechecks decisions inside one SQLite transaction. It never replaces reviewed boxes. Flags identify no detection, low confidence, multiple candidates, area >25% of the image (configurable `--large-area`) and disagreement with the previous top candidate (IoU <0.5). These are review hints, not approval rules. Original and revised predictions, versions and confidence values remain in versioned comparison JSON and the candidate table. Revisiting a reviewed image retains the predictions actually used for its decision.

## Outputs, audit and rollback

`auto_labels/reviewed/feedback/cycles/<version>/` contains the cycle plan, isolated dataset/config, gold manifest, training logs, best `.pt` and `.onnx`, holdout comparison, model metadata and unreviewed candidate comparisons. Blocked runs contain only a plan. Failed runs are incomplete, with no model promotion. `training_started.json` records the start, not success. Only a successful comparison and registry promotion establish an active version.

`review.sqlite3` adds `feedback_models`, `feedback_meta`, `candidate_versions` and append-only `feedback_events`. Existing decisions and audit rows are preserved. Reviewed derived labels/reports still have backups; training/candidate artifacts use new versioned folders. No source dataset label is modified.

```powershell
# Model versions, metrics and exact review counts
.\.venv\Scripts\python.exe -B experiments\display_alignment\feedback.py status

# Restore the original candidate detector; no production change
.\.venv\Scripts\python.exe -B experiments\display_alignment\feedback.py rollback --version initial

# Restore a previously promoted model listed by status
.\.venv\Scripts\python.exe -B experiments\display_alignment\feedback.py rollback --version VERSION
```

Rollback is audited and preserves reviewed decisions. Rejected models cannot be activated. Original predictions are restored for remaining images when rolling back to `initial`; other promoted versions regenerate remaining candidates into a new rollback comparison folder. Resume/reload images in the GUI to see the active candidate version. No model version automatically approves a prediction.
