# Existing detector auto-labeling

The active production checkpoint is `runs/odo_detector/weights/best.onnx`. Embedded metadata declares a YOLO11n detector trained for one class: **0 = odometer_display**. It expects fixed `[1,3,640,640]` input and produces raw `[1,5,8400]` predictions. This is distinct from `training/detector_dataset/data.yaml`, where class 0 is mechanical_odometer and class 1 is digital_odometer. Generated labels use the production model's single-class mapping, not the separate export mapping.

The workflow imports only `analysis.detector.DisplayDetector`, preserving its square letterbox with padding 114, channel swap BGR→RGB, 1/255 normalization, raw XYWH decode and NMS. It does not import or start the production service. The selected checkpoint is the existing production detector, with no download or training. No comparative checkpoint quality claim is made without evaluation evidence.

```powershell
# Inventory and metadata only; writes nothing
.\.venv\Scripts\python.exe -B experiments\display_alignment\auto_label.py --dry-run

# Run or safely resume with the same settings
.\.venv\Scripts\python.exe -B experiments\display_alignment\auto_label.py

# Different settings require a separate output directory
.\.venv\Scripts\python.exe -B experiments\display_alignment\auto_label.py --output dataset\train\auto_labels_conf050 --conf 0.50 --review-conf 0.10 --nms 0.45 --imgsz 640
```

Default input: `dataset/train/train`; output: `dataset/train/auto_labels`. Images are read recursively. Results use `labels/<relative-image-stem>.txt` containing `0 center_x center_y width height` normalized to OpenCV's decoded image dimensions. OpenCV applies EXIF orientation; recorded raw dimensions and EXIF metadata make this distinction explicit. No source image is copied or modified. Previews live under `previews`, with confidence/class overlays; uncertain detections are drawn for review but never written as guessed labels.

Exactly one detection above the acceptance threshold yields a proposed YOLO label. Multiple candidates above the review threshold, low confidence, no detection, corrupt images, and ambiguous output filenames are recorded for review without a new label. Images with existing adjacent `.txt` or sibling `labels` files are skipped for label generation. JSON human annotations remain untouched, and no generated result becomes human-approved. Existing labels in other project exports are separate evidence, not training targets to overwrite.

`config.json` freezes the model hash, detector implementation hash, configuration and source inventory. Changing any of these requires another output directory. Per-image JSON records allow resumption; saved previews and labels are hash checked. An interrupted image may reuse identical partial output, but different content is never overwritten. Corrupt-image errors are recorded and processing continues; already-recorded errors are retained on resume. Derived outputs and completion reports are immutable; manual edits cause a clear mismatch error. Use a new output version for retries under changed settings.

`report.json` contains per-image detections, scores, pixel and normalized boxes, statuses, source hashes, timing and dimensions. `report.csv` provides one row per detection or image with none. `review.json` lists all cases without an automatically accepted label. `contact_sheet.jpg` samples up to 36 evenly spaced annotated previews; inspect individual previews for all results. All proposals require human review before any merge or training.
