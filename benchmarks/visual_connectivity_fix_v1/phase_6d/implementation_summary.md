# Phase 6D completion update

Completed transformation capture and reduced visual crop retention. `rotate_bound` and `crop_region` support backward-compatible opt-in metadata returns. Reliability records deskew crop/rotation/resize-order data and uses the actual OCR-preprocessed frame dimensions. Region-recovery images are retained on Trial only when `OCR_VISUAL_SHADOW=1`; selected recovery crops are passed directly into visual verification. Cropped recovery captures its direct rectified image and invokes shadow before returning the same legacy tuple. `visual_pipeline` reports localization and verification elapsed times internally.

Validation: 123 tests pass (118 existing + 5 new). The eight available real reference responses match Phase 6C semantic baselines with shadow off/on. Missing: od7.webp and odo1.jfif.
