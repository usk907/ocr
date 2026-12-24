# Test annotation correction

Current review version: `training/detector_test_review/v20261222T132417126530Z`.

Open the local annotation window:

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\test_set_review.py review --run training\detector_test_review\v20261222T132417126530Z
```

The queue contains all 30 external V images with missing labels. Their canvases start without any box. The six internal positives have existing human approval verified against the export manifest and image SHA-256, and are preserved in the version snapshot. No inference proposals are displayed during annotation to avoid biasing the test ground truth.

Enter a reviewer name. Draw a rectangle tightly enclosing the cumulative odometer/total mileage reading. Include the complete digit window and fractional wheel where present. Exclude speedometer dials, instantaneous speed, trip A/B, gear position and clocks. Use the mouse wheel to zoom, scrollbars to pan, corner handles to resize, and the magnifier to inspect boundaries. Confirm the checked boundary box and press A to save. Use X only if no visible odometer reading exists, U if ambiguous, and S to defer. Left/Right navigate, N jumps to the next undecided image, Ctrl+Z undoes a draft. Review decisions and timestamps are saved in `reviewed/review.sqlite3`; corrected class-0 labels and reports are derived separately. Explicit reviewed negatives have no positive label in the review folder. During evaluation export they receive an empty label file.

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\test_set_review.py status --run training\detector_test_review\v20261222T132417126530Z
```

Every queued image needs a saved positive, negative or uncertain decision before corrected evaluation. Uncertain and potential cross-split duplicate candidates are excluded. Skips must be resolved. The original dataset is preserved, including missing label files; original positives and image/label hashes are captured in `snapshot.json` and copied labels in `original_labels`. The split scan checks actual images across train, val, ext_val and test using exact SHA-256, manifest group IDs, rotation-aware dHash and pHash. Potential test overlaps are quarantined automatically. These perceptual checks catch common near duplicates but cannot prove that every edit or related scene is absent, or establish the checkpoint's actual training provenance. Verify any known related images against the original training manifest before making independent-test claims.

After review, run:

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\test_set_review.py evaluate --run training\detector_test_review\v20261222T132417126530Z
```

Evaluation reads the requested `Downloads/best_detector_v2.onnx` with its frozen hash, 640 input, confidence 0.35, NMS 0.45 and top 5 detections, matching historical evaluation settings. No threshold search is performed. It runs the detector once per original image and uses identical predictions for original and corrected scoring. The old full-set metrics assume missing labels are background; a second original metric set uses exactly the corrected eligible subset. AP follows the project's existing 101-point interpolation at IoU 0.50 and 0.50–0.95, at the fixed detection capture threshold. False positives are unmatched predicted boxes at IoU 0.50. Green overlays show label boxes, red boxes show predictions with confidence. Output includes per-image records, comparison metrics, and a fresh evaluation-only image and label directory. Uncertain and overlap exclusions are recorded explicitly. The original baseline is already saved under `evaluations/v20261222T132427756714Z`.

The feedback training entry point rejects test review versions. The original model, dataset and production configuration remain intact.
