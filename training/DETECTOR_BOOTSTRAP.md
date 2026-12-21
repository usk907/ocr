# Human-in-the-loop detector bootstrap

## Status

- 878/878 originals are present and match their recorded SHA-256 values.
- The initial queue contains 100 distinct perceptual groups, split into 50 mechanical-review and 50 digital-review quota buckets. These are review goals, not verified classes. Provisional metadata hints currently classify 33 mechanical, 14 digital, and leave 53 unknown; choose/correct the class manually before approval.
- Ten earlier pilot boxes were imported by SHA-256 into the queue as yellow, unapproved suggestions. They are known to include false/partial boxes; inspect and redraw. No `annotations_pilot_50.json` file was found.
- 0 boxes are human-approved. The detector exporter currently exports no images.
- The 50/50 queue prioritizes sharpness, image size and exposure; image readability must still be confirmed by the annotator. Near-duplicate dHash clusters are excluded from duplicates within the selection. Vehicle/session metadata is not available, so visually correlated but non-duplicate photos still need a shared `group_id` before export.

## Annotate

From `C:\Users\kusha\ocr`, run `training\.venv\Scripts\python.exe training\annotation_tool\detector_serve.py`, then open http://127.0.0.1:8765/detector. Draw one box, choose a class (M or D), and approve (A). Use S to skip unclear images. Zoom and rotate with +/- and R. The tool autosaves to `training/annotations/detector_annotations.json`, tracks progress, and locks approved annotations. Original image files are served read-only.

## Export and train in Colab

After approvals, run `training\.venv\Scripts\python.exe training\annotation_tool\export_detector.py`. Only approved boxes export to YOLO format with classes `0 mechanical_odometer`, `1 digital_odometer`; duplicate/perceptual groups remain in one split. Optionally run `package_for_colab.py`, copy the ZIP to Drive at `MyDrive/odometer/detector_dataset.zip`, and open `training/colab/train_odometer_detector.ipynb` in Colab. It checks for a GPU, validates labels, fine-tunes a lightweight pretrained model for 50 epochs at 640px with auto batch, checkpoints/resumes, evaluates, previews predictions and exports ONNX.

The 15% test split is an internal holdout, not an independently collected unseen test set. Do not treat it as independent evaluation.

## Later model-assisted suggestions

After training, run `training\.venv\Scripts\python.exe training\annotation_tool\propose_remaining.py --model PATH_TO_CHECKPOINT`. It adds unapproved proposals only; review them in the same detector UI.
