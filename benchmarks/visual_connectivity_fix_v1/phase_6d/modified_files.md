# Modified files and locations

- `analog_deskew.py:8-32` — optional affine capture.
- `analysis/reliability.py:261-318`, recovery Trial constructors, `read_dashboard` deskew and shadow/crop return branches — perspective capture, crop retention gate, recovery verification.
- `analysis/cropped_odometer.py:91-170,647-700` — optional crop transform/diagnostics, backward-compatible return.
- `analysis/visual_pipeline.py:20-160` — direct crop mode and stage timings.
- `tests/test_phase6d_recovery.py` — five tests.

Backups and source hashes: `backups/20261216_115717/` and `backups/20261216_120044/`.
