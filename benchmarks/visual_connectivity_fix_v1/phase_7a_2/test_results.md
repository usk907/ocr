# Phase 7A.2 validation

- Focused tests: 7 passed, covering cp1252 Unicode logging, preservation of OCR values, propagation of unrelated stream errors, vertical rectification, short-vertical-fragment rejection, horizontal rectification, and crop-transform metadata.
- Full suite: `.venv\Scripts\python.exe -B -m unittest discover -s tests -v` with UTF-8 environment => **143 passed, 0 failed** (1.875 s). The environment emits one Starlette/httpx deprecation warning.
- Targeted runtime: final baseline and shadow comparison covered 57/57 unique failures each; 114 HTTP 200 JSON responses, zero exceptions. A final structured shadow pass captured per-candidate logs and debug crops for the same 57 failures; all 57 returned HTTP 200 with zero exceptions. Mode semantics matched 57/57 after excluding processing time.
- od7: final standalone API retest returned HTTP 200 valid JSON; output matched its provisional saved label.
- Correct-case safeguard: 50 previously correct labeled images rerun after final source change; 50/50 remained numerically exact, 0 HTTP/API exceptions.
- Syntax parsing passed for all 9 modified or new Python files. Final shadow diagnostic artifacts: 5,745 files under `debug_images/`.
- No 878-image rerun; no dependencies installed; no deployment.
