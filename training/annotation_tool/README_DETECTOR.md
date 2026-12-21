# Review the initial detector proposals

The dedicated queue contains the 103 imported AI visual box proposals. Five entries already have an existing human-approved box and are locked; 98 entries need review. AI proposals are never automatically approved.

From PowerShell at `C:\Users\kusha\ocr`, launch:

```powershell
training\.venv\Scripts\python.exe training\annotation_tool\detector_serve.py
```

Open `http://127.0.0.1:8765/review`. The original images are served read-only. Press **E** to enable box editing, drag inside the box to move it, drag a corner to resize, or drag outside to draw a replacement. Press **M** or **D** to confirm the display class, then **A** to approve. **R** rejects, **S** skips, arrows navigate, and +/- zoom. Changes autosave to `training/annotations/detector_review_queue.json` and the merged workspace at `training/annotations/detector_annotations.json`. No reading transcription is required.

Status/progress is in `training/annotation_tool/annotation_progress.json`. Flagged proposals are in `training/annotations/uncertain_detector_proposals.csv`.

## Export and package

The current `training/detector_dataset/` export contains only the 42 previously human-approved boxes. It is group-aware (30 train / 6 validation / 6 internal test) and is safe to regenerate with:

```powershell
training\.venv\Scripts\python.exe training\annotation_tool\export_detector.py
```

After every queue item has a human disposition (approved, rejected, or skipped), rerun the export and create the final Colab ZIP:

```powershell
training\.venv\Scripts\python.exe training\annotation_tool\export_detector.py
training\.venv\Scripts\python.exe training\annotation_tool\package_for_colab.py
```

The packager refuses to run while proposals remain unresolved or any split is empty. The ZIP is `training/odometer_detector_colab.zip`; it includes approved train/validation/test images and labels, manifest, provenance, notebook, license note, and instructions. It excludes the virtual environment, credentials, and unrelated files.

The notebook uses Ultralytics YOLO11n, which defaults to AGPL-3.0 for code, pretrained weights, and resulting models. For commercial closed-source deployment, confirm whether an Enterprise License is required.

## Later model-assisted proposals

After the initial model is trained, run:

```powershell
training\.venv\Scripts\python.exe training\annotation_tool\propose_remaining.py --model path\to\best.pt
```

The script proposes boxes only for images without an existing or human-reviewed disposition, appends proposals to the review queue, and never approves them.
