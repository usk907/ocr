# Odometer Annotation Studio — Version 2

An isolated, local FastAPI + HTML/CSS/JavaScript canvas application. No production OCR modules are imported. Original datasets, weights and previous benchmarks are read-only inputs. There are no cloud accounts, CDN assets, external APIs, training routines or automatic package/model downloads. Model proposals are always **unverified**.

## Launch on Windows 11

Open PowerShell and run:

```powershell
Set-Location -LiteralPath 'C:\Users\kusha\ocr\Odometer_Annotation_Studio'
.\launch_studio.ps1
```

Then open **http://127.0.0.1:8790** in your local browser. The launcher uses the existing `C:\Users\kusha\ocr\.venv\Scripts\python.exe` and installs nothing. If script execution is restricted, use the equivalent command without changing system policy:

```powershell
& 'C:\Users\kusha\ocr\.venv\Scripts\python.exe' -B 'C:\Users\kusha\ocr\Odometer_Annotation_Studio\app.py'
```

The server binds only to loopback; do not expose it over a tunnel or public interface. Ctrl+C stops this Studio server. It does not control the production OCR service. During implementation, only a separate synthetic validation server was started and stopped; it is no longer running.

Optional port and separate annotation workspace:

```powershell
.\launch_studio.ps1 -Port 8791 -DataDirectory 'C:\Users\kusha\ocr\Odometer_Annotation_Studio\my_review_data'
```

`config.example.json` is a configurable template, not an active model/dataset selection. Copy it to a new local JSON file, replace placeholders, and launch with `python -B app.py --config path-to-config.json` or `launch_studio.ps1 -ConfigPath path-to-config.json`. Host must remain loopback. The PowerShell `-Port` option takes precedence over the JSON port. Data directory may be relative to the config file. Dataset/model/benchmark paths prefill controls; they are never loaded, imported or inferred automatically. Prefer absolute input paths.

Requirements are listed in requirements.txt. The existing environment passed tests without installs. Pillow is required for EXIF and image I/O; NumPy/OpenCV handle transformations; SQLite is standard library. Optional inference additionally needs an already-installed compatible Ultralytics/PyTorch stack. CUDA GPU0 can use the RTX3050 if the installed runtime supports it; annotation/export work on CPU without any model. Missing dependencies or incompatible exports produce an error; they are not installed automatically.

## Dataset loading and image identity

Choose the **extracted original image directory**, using Browse or a text path, then Load directory. Filenames with spaces and nested directories are supported. `dataset/train.zip` was inspected and contains878 image entries. This application does not alter or extract that archive. Existing duplicate documentation identifies `od12 - Copy.jpg` and `od12.jpg` as an exact duplicate pair. Registration independently computes raw-file SHA-256 and validates images; its report shows invalid entries instead of hiding them.

Do not point the scanner at the whole project. Each annotation database binds to one dataset root; use a new DataDirectory for a different dataset. Raw image dimensions, EXIF tag, original relative path and hash are recorded. Existing image hashes cannot change during rescan/save/image preview/export. New files can be registered by rescanning; missing or modified originals cause explicit errors when used. Originals are never overwritten. Images are decoded one at a time; the browser requests only the selected image. The initial hash/dHash scan is sequential and may take time. Metadata for878 images is small and held in the browser; image pixels are not loaded together.

Last selected image is persisted. Previous/Next/Skip/Go work within the current filter. Filters distinguish completed, unannotated/draft, unreadable visible positives and hard negatives. Skip is a review state, not an invented label.

## Annotation workflow

1. Inspect the image. EXIF correction is automatic, including mirrored orientations. Use90°/180° and fine clockwise rotation to set **correct reading orientation**. Wheel zooms around the cursor; Pan/middle-drag moves the view. Grayscale and contrast affect the preview only. Fit resets camera; Reset transformations resets reading rotation/fine angle and preview adjustments, preserving region annotations.
2. Draw a box by dragging, or click four polygon vertices **in cyclic perimeter order**. Polygons must be convex, in bounds and non-degenerate. The polygon is authoritative; its enclosing original-coordinate bounding box is also calculated and stored on save. Move/resize exposes corner handles; drag inside to move. Delete region removes geometry. Ctrl+Z/Ctrl+Y and Undo/Redo operate on current-session edits; changes committed to SQLite also remain in permanent history.
3. Enter the raw digit string as text, including leading zeros, and separately enter manually verified mileage. Neither is inferred from the other. Decimal position is the count of digits before the decimal; blank means unknown. Fractional wheel, display type, unit, blur, glare, partial visibility, visibility, readability, vehicle/dashboard groups and notes are recorded independently. Unknown is a valid explicit value.
4. A visible but unreadable odometer: supply verified region geometry, check visible, leave readable unchecked, and do not invent digits/mileage. It is eligible for detection, excluded from recognition.
5. A hard negative: inspect and confirm no odometer region; remove odometer geometry, uncheck visible/readable and select speedometer/fuel_indicator/trip_meter/dashboard_text/other. A failed detector proposal never sets hard negative automatically.
6. Set status Completed and explicitly check Human verified only after inspection. Save annotation. Completed edits auto-save after650ms; navigation saves dirty work. Drafts can be saved explicitly or by navigation. Unknown/invalid fields return actionable errors. A readable verified record requires digits and manually verified mileage; a positive verified record requires visible geometry. No confidence score verifies an annotation.

Verified records are locked. Unlock verified record asks for explicit confirmation; saving a replacement uses both the expected revision and replacement acknowledgment. Concurrent/stale edits are rejected, so another browser cannot silently overwrite a newer revision. Previous values are preserved in History and in database backups. To preserve leading zeros, use the JSON/TSV digit string as authoritative; spreadsheet apps may coerce CSV numeric-looking text unless imported as text.

## Proposals

Expand Dataset review, proposals and export. Import standard YOLO labels (class,cx,cy,w,h, optional confidence) or OBB labels(class+eight normalized point coordinates). Choose **raw file** or **preview** coordinate space explicitly. Preview import also uses the selected orientation/fine angle; import separately for collections with different transforms. Paths match relative labels first; a unique basename fallback is allowed, ambiguous matches fail. Missing labels and locked verified records are listed in the result; empty files do not automatically create hard negatives. Imports may partially succeed before a later invalid file is reported; all imported objects remain unverified and have revision history.

For optional local proposals, supply an existing model path and CPU or CUDA GPU0. No `best.pt` was located in the inspected workspace. An existing detector ONNX is available at `runs/odo_detector/weights/best.onnx`; it is not assumed to be the newly trained YOLO26n model. Supply the desired trained artifact explicitly. Ultralytics automatic installation and online checks are disabled. Predictions are generated only after clicking Generate for this image; one model is cached. Confidence, class ID, cardinal/fine orientation, source and pending/accepted/rejected state are shown. Accept/correct copies geometry into a **draft**, never verifies it. Correct manually, reject spurious proposals, and verify separately. Manual annotation works when the detector fails. RapidOCR/OpenOCR are intentionally not loaded: recognition ground truth is human supplied, not OCR guessed.

## Groups, benchmark protection and splitting

Import the fixed20 manifest from `C:\Users\kusha\ocr\OdoOCR_Hybrid_Colab\manifests\custom_test_20.json`. The actual local manifest is available and was inspected; do not replace it with a random subset. All20 images must match uniquely in the chosen dataset. Relative path match is preferred; a unique filename fallback supports selecting the extracted `train` subdirectory itself. The importer hashes matching originals and checks declared hashes when present. Missing/ambiguous images fail; no replacements occur.

Review Duplicate / near-duplicate report and assign vehicle/dashboard group names. Exact SHA matches, conservative EXIF-normalized64-bit dHash pairs(Hamming≤4) and common manually assigned vehicle/dashboard groups form connected components. Every component stays in one split. dHash is a heuristic candidate detector, not proof of visual identity or an exhaustive near-duplicate finder; manually group additional correlated photos. Conservative false-positive links remain together, potentially reducing split balance.

Draft grouped splits uses deterministic component hashes targeting80/10/10 buckets. It does not guarantee exact proportions for small/uneven groups. Components touching any fixed20 image cannot enter independent test. A manual partition choice assigns the entire selected component; contradictory within-component assignments fail. Existing choices are retained for other components. Review the report, check the explicit vehicle/dashboard-group review acknowledgment, and click Finalize reviewed splits. **No split finalizes automatically.** Saving any annotation invalidates finalized split review; finalize again after reviewing changes. Export rechecks versions, components and benchmark isolation, including changes occurring during export.

## Export outputs

Export writes a new UUID directory under the selected annotation data directory's `exports/`:

* `yolo/images/{train,val,test}` and matching normalized single-class labels, plus data.yaml. Images are new EXIF/orientation-corrected PNG copies. Valid verified hard negatives have empty label files.
* Optional `yolo_obb` includes verified **four-point polygon** positives and verified negatives; ordinary boxes are not silently claimed as verified polygons.
* `openocr/crops/{train,val,test}` contains correctly oriented, perspective-rectified crops; train.txt/val.txt/test.txt contain relative image path, tab, exact raw digit string. Only verified readable positives with manually entered mileage/digits are included. Unreadable positives never receive recognition labels.
* `master.json` / `master.csv` retain all annotation states and original identity with assigned split; these are review/audit manifests, not automatically valid training labels. Only verified records enter actual training image/label directories.
* quality_report.json, coverage_report.json, duplicate_report.json and split_integrity_report.json document exclusions, invalids, exported counts, grouping and partition integrity.

Exports are staged in a `.incomplete` directory and become a finished UUID directory only after validation. A failed export leaves its clearly marked incomplete directory for inspection; it is not a final dataset. Originals and previous exports are not overwritten or deleted. `data.yaml` paths are relative to its directory (no project-wide path override). Keep the dataset folder intact when transferring within an authorized local workflow. No training is launched.

## Persistence and recovery

Default state is `Odometer_Annotation_Studio/data/annotations.sqlite3`: WAL journaling, FULL synchronous commits, optimistic revisions, append-only before/after change records and persistent last-image cursor. Every completed save creates versioned JSON, CSV and SQLite snapshots under `data/backups/<UTC timestamp>/`; Backup creates one manually. Snapshot files share one consistent SQLite read snapshot. Draft saves are transactional even before backup.

After an unexpected shutdown restart with the same DataDirectory; SQLite recovers committed transactions. For backup recovery, stop Studio, preserve the current data directory, copy a chosen backup SQLite file into a **new** recovery directory named `annotations.sqlite3`, then launch using that new DataDirectory. This keeps the current records intact while you inspect recovery. Do not overwrite the production dataset or delete originals. Native directory picker requires Windows Tk support; the text directory field remains available if Tk is unavailable.

## Validation

```powershell
& '..\.venv\Scripts\python.exe' -B -m unittest discover -s tests -v
node --check static/app.js
node tests/frontend_test.cjs
```

Python tests use synthetic images and temporary databases: all eight EXIF pixel transforms, cardinal/fine inverse mappings, polygon validity, persistence/revision locking/backups, proposal imports, duplicate/benchmark leakage and detection/recognition export separation. Node tests exercise the actual canvas handlers with a mocked DOM/canvas: coordinate mapping, box drawing, resize/move, undo/redo and verified locks. Node is only needed for these tests, not annotation.

See VALIDATION_REPORT.md and validation.json for results and integrity checks. Browser visual validation was attempted but the available automated browser could not connect to this environment's loopback server; no successful screenshot or end-to-end visual check is claimed. The independent test server was stopped. Real detector/CUDA inference was not run because the requested trained model was not supplied. `validation_demo/images/Synthetic dashboard.png` is synthetic demonstration material only, not a company dataset annotation.
