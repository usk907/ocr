# Review all 865 odometer display boxes

Launch from the repository PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\box_review.py
```

Every image from the original prediction report is included, in report order: 222 single predictions, 428 multiple candidates, 150 low confidence, and 65 no detection. No candidate is approved automatically. The tool reads the original image, verifies its hash, and uses the same OpenCV EXIF orientation and dimensions as the detector. The orange overlays show every candidate and its confidence. The first candidate is an editable starting point only. Its confidence does not establish correctness.

Select another candidate in the list if useful. Draw on empty image space or press **D** to start a new rectangle. Drag inside the green box to move it; drag its square corner handles to resize it. The box must enclose the complete odometer display window, including its fractional wheel/decimal where present, while excluding the surrounding speedometer dial. The selected crop and 4× cursor magnifier help inspect boundaries. Wheel or Zoom buttons enlarge the image; scrollbars pan; **F** fits the image. All edits stay in source image coordinates as zoom changes.

Enter a reviewer name. Before approving, check **I checked visible display boundaries**. This is a human confirmation, not a computed test. **A** saves an unchanged candidate as `approved` or a modified/drawn box as `corrected`, then advances. Geometry checks cannot detect a whole-gauge box: the reviewer must reject or correct it. If you cannot establish boundaries, use **U** for `uncertain`. Use **X** for `no_display` only after checking that no odometer window is present. Both require confirmation and save without a label. Optional notes document ambiguity or decisions.

**Left/Right** navigate, **N** jumps to the next image without a decision, and **Ctrl+Z** undoes box edits. Keyboard actions are suppressed while typing in text fields. Unsaved box drafts prompt before navigation or closing. Saved decisions survive restarts, and the tool resumes at the last image. No unreviewed confidence bucket is skipped. Previous decisions may be revisited; edits require a new approval confirmation.

Outputs are separate under `dataset/train/auto_labels/reviewed/`:

- `labels/<source-stem>.txt`: class 0 (`odometer_display`), normalized YOLO XYWH, only for approved/corrected boxes.
- `review.sqlite3`: transactional decisions, full before/after audit events, source prediction fingerprint, last position. Full SQLite backups are made on session startup.
- `report.json` and `report.csv`: all 865 images, remaining status or saved decisions, original predictions/confidences and final boxes.
- `backups/`: previous reviewed label/report versions before replacement; labels whose approval is retracted are moved here.

SQLite is authoritative. If a process stops after committing a decision but before exporting a label, restarting regenerates derived labels and reports. A changed original prediction report prevents resuming the old review session. Never edit the prediction report to update reviews. Original images, raw predictions, existing box/corner annotations and production code are not written.

Show counts without opening the GUI:

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\box_review.py --report
```

`reviewed` includes approved, corrected, uncertain and no-display decisions. `remaining` means no saved human decision. Uncertain cases remain unsuitable as positive training labels. Nothing is merged and no training action exists in this tool.
