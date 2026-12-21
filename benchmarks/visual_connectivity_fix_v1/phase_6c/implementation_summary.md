# Phase 6C implementation summary

`read_dashboard` now invokes shadow verification for any selected full-family orientation when `OCR_VISUAL_SHADOW=1`, rather than restricting it to orientation 0 (`analysis/reliability.py`, `resolve_full_trial_frame` and final hook). The selected frame is deterministically reconstructed using OpenCV rotations and checked against Trial provenance dimensions. Region/deskew winners are explicitly skipped; no competing candidate scan was added. `visual_pipeline.run_visual_shadow` validates provenance and frame dimensions and adds provenance fields to diagnostics. Visual exceptions remain isolated and never alter selected OCR fields.

All 118 tests pass. Eight available reference images were compared with shadow disabled/enabled: semantic response objects match.
