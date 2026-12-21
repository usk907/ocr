# Phase 6B implementation

Added reusable affine/homography point mapping with inverse mapping and exact quarter-turn pixel-coordinate matrices in `analysis/odometer_localization.py` (`transform_points`, `inverse_transform_points`, `rotation_matrix`). Localization rejects invalid/nonfinite coordinates, invalid provenance, and padded windows outside the paired image instead of silently clipping. Proposal metadata now includes coordinate space, frame dimensions and the actual rectification homography. Existing call signature remains compatible.

No OCR ranking, confidence or API behavior changed. Full image diagnostics for `od51.jpg` were not produced because this stage did not run model inference to acquire paired detection sets; see `od51_localization_analysis.md`.
