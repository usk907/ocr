# Phase 7A.1 execution and validation

- Failure dataset: 43 incorrect nonblank labeled records, 14 blank records, 5 false acceptances (included in the 43), and od7 exception (overlaps one blank). SHA-256 deduplication produced 57 unique target images.
- Target-only shadow/API diagnostics: 57/57 completed. No other corpus images were rerun. Existing Phase 7A baseline and shadow JSONL files were read only.
- Debug output: 2967 files under `debug_images/`, including localized crops, segmentation boundaries, individual cell masks, polarity variants, templates, and per-image count metadata where generated.
- Regression suite: `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`; `.venv\Scripts\python.exe -B -m unittest discover -s tests -v` => 136 passed, 0 failed (1.802 s). One Starlette/httpx deprecation warning.
- Production source files were not edited; no ranking, threshold, automatic correction, API, or Java behavior changed.
