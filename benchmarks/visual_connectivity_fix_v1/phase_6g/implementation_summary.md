# Phase 6G implementation summary

Added `analysis/decimal_verification.py` for independent mechanical wheel and digital point evidence. `visual_verification.verify_odometer_candidate` now attaches that evidence and no longer returns the previous unsupported-layout status for digital decimal input; it emits competing whole/decimal diagnostic reconstructions while preserving the OCR string. The digital point detector treats compact baseline components as candidates, not proof. Mechanical contrast is explicitly insufficient alone. All classification is diagnostic; parser behavior and API semantics are unchanged.

All 136 tests pass. Eight available image APIs returned identical semantic responses in shadow mode off/on and matched saved Phase 6F result fields.
