# Odometer OCR dataset preparation

Original images are kept under `original_images/`. Detector annotation and exports are isolated from production OCR and benchmarks. No GPU model training has been run.

## Review the imported odometer boxes

From PowerShell at `C:\Users\kusha\ocr`, run:

```powershell
training\.venv\Scripts\python.exe training\annotation_tool\detector_serve.py
```

Then open `http://127.0.0.1:8765/review`. This serves the 103 imported AI proposals only. Five entries already have a human-approved box and are locked; 98 proposals remain pending. Press E to edit, M/D to confirm class, A to approve, R to reject, S to skip, and arrows to navigate. Autosave writes to `annotations/detector_review_queue.json` and the merged `annotations/detector_annotations.json`.

## Export and package

Regenerate the approved-only YOLO dataset:

```powershell
training\.venv\Scripts\python.exe training\annotation_tool\export_detector.py
```

Once each queue entry is approved, rejected, or skipped, create the final package:

```powershell
training\.venv\Scripts\python.exe training\annotation_tool\export_detector.py
training\.venv\Scripts\python.exe training\annotation_tool\package_for_colab.py
```

The package command creates `odometer_detector_colab.zip`; it refuses an unresolved queue or an empty train/validation/test split. The ZIP includes only approved YOLO images/labels, manifest and provenance, the Colab notebook, license note, and instructions. It excludes the virtual environment, credentials, and unrelated project files.

`annotation_tool/propose_remaining.py` is ready for use after training. It adds unapproved model suggestions to the review queue and never approves a box.

## Licensing

The notebook uses Ultralytics YOLO11n. YOLO11 code, pretrained weights, and models trained with it default to AGPL-3.0. Confirm current terms and obtain the applicable license path before commercial deployment; see `MODEL_LICENSE.md`.
