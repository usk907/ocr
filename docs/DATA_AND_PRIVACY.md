# Data format, splits and privacy

## Manifest

CSV header:

```csv
path,reading,group_id,display_type,source
cropped/meter_001.png,81606.4,meter_001,mechanical,approved_dataset
```

- `path`: image of a single already-localized odometer display crop; absolute or relative to `--image-root` (otherwise relative to the manifest directory).
- `reading`: digits and at most one decimal point. Do not include units or spaces.
- `group_id`: required group for all images from the same physical meter, vehicle, capture session, video burst or synthetic style family. Every group is assigned entirely to one split.
- Optional metadata columns are retained in split manifests but are never fed as model features.

For full-dashboard images, perform localization outside this starter and provide a reviewable crop manifest. The CRNN here is not an odometer detector. Keep original source labels separately and have labels independently verified before training.

## Split policy

`split_dataset.py` shuffles unique groups with a fixed seed and allocates approximately 80/10/10 of the groups to train/validation/test. It requires at least three groups and refuses missing group IDs. Use more independent physical devices/sessions where possible. Never use the test split to choose preprocessing, epochs, thresholds or checkpoints.

## Privacy defaults

- Drive mounting is disabled in the notebook (`ALLOW_GOOGLE_DRIVE_ACCESS = False`).
- No notebook cell copies files to Drive. Select a Drive input or output folder only after approval.
- Colab uses a remote Google-hosted runtime. A Drive mount grants that runtime access; do not mount proprietary data without company approval.
- Local synthetic crops contain no company data. Generated crops and manifests are stored under `experiments/OdoOCR/data_synthetic/`.
- Keep API keys, cloud credentials, usernames and signed image URLs out of notebooks, manifests, logs and checkpoints.
- Do not upload the production source tree. If approved, transfer only this isolated `experiments/OdoOCR/` package and exclude credentials, datasets, `.venv`, benchmark reports and backups.
