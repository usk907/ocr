# Integration issues

- **High — visual shadow bypasses transformed winners:** `analysis/reliability.py:1018-1028` only invokes hook for full/orientation=0 and only after crop fallback block; early `return cropped_result` at 1002-1003 bypasses it.
- **High — image provenance missing:** `Trial` fields at `analysis/reliability.py:13-20` retain orientation integer but no source frame/transform. Deskew trial detections use crop-local coordinates while orientation remains original index (`reliability.py:930-946`), unsafe to apply to base image.
- **High — localized window strict boundary clipping:** `analysis/odometer_localization.py:54-57` rejects any expanded corner outside image rather than clipping or padding.
- **Medium — reading count assumed:** `visual_pipeline.py:38-44` takes digit count from OCR; `verify_odometer_candidate` receives same candidate, so missing/extra digit recovery is unavailable.
- **Medium — synthetic reconstruction:** `display_reconstruction.py:106+` renders OCR-provided sequence; similarity is useful diagnostic, not accuracy probability.
- **Low — dead helper:** `main.py:100 make_center_dial_zoom` has no call site in active modules.
- **Medium — API surfaces differ:** `/analyze` uses legacy reliability; `/v2/analyze` uses engine/pipeline/validation.
