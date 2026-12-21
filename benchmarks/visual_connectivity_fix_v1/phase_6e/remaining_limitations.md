# Remaining limitations

- Artifacts currently include localized source windows, segmentation cell candidates, selected expected/best templates, and OCR/visual reconstructions. They do not include a composed boundary overlay or a full source dashboard copy.
- Reuse of segmentation/template scoring across shared windows is not yet implemented; template banks remain cached.
- Crop-level memory is limited by existing proposal caps and shadow-only retention, but peak RSS was not measured.
- Candidate physical-window equivalence uses parent provenance and box signatures; rotated boxes may not deduplicate across coordinate systems.
- Visual scores are diagnostic similarity only; no probability calibration or automated choice.
- Decimal placement and independent digit-count recovery remain unsupported.
- `od7.webp` and `odo1.jfif` were unavailable.
