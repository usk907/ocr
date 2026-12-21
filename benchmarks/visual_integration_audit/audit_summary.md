# OCR pipeline integration audit

Audit date: 2026-12-16. Runtime source was not modified. Unit suite: 104 passed. Syntax: 39 files parsed. Real API runtime attempted for listed available references and four synthetic reconstructions with shadow off/on. Results: see `runtime_test_results.csv`; modes matched semantics for all available paired images. Missing: odo1.jfif and od7.webp. Existing visual shadow is wired but conditional, and does not alter API output. It is not connected for rotated, region, deskew, or cropped winner candidates. Current od51 runtime returns redo/null (pass rotated_180_region), not expected 81606.4.

## Answers
1. No: all modules are not fully connected to the legacy request path.
2. `make_center_dial_zoom` appears unused; v2 modules are not part of `/analyze` though used by `/v2/analyze`; template statistics/reconstruction variant helpers are not needed by runtime verification.
3. Shadow hook bypasses non-full/nonzero-orientation candidates and crop fallback early returns.
4. Visual reconstruction participates only in shadow mode when a linked candidate reaches the restricted hook; tested cases showed no evidence of hook execution.
5. od51 does not reach hook because selected trial is rotated_180_region; historical CW/790918 sequence wasn’t reproduced; aspect gate documented above.
6. Missing exact transform provenance and calls for rotated/cropped/recovered candidates.
7. No source files were modified, so existing fixes remain preserved.
8. Likely changes: reliability.py, Trial provenance; visual_pipeline/localization/verification integration; tests for coordinates, decimal and API invariance.
9. Implement provenance → frame-aware localization → independent visual evidence → shadow coverage → calibrated validation → opt-in correction.
10. Require labeled representative real-image regressions, orientation/crop transforms, adversarial digits/trip/clock, decimal wheel and digital point, low-quality cases, shadow semantic invariance, CPU/RAM/latency profiling on target-like hardware.
