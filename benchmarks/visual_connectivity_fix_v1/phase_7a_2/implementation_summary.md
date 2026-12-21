# Phase 7A.2 implementation summary

## Changes made

1. Added `analysis/diagnostics.py:7` `diagnostic_print()`. It retries only `UnicodeEncodeError` using an escaped representation in the configured stream encoding. Recognition strings remain unchanged; unrelated I/O exceptions propagate. The alias is used by all OCR-path modules with diagnostic `print()` calls.
2. Updated `analysis/reliability.py:263–280` `rectify_candidate()` to normalize tall rotated OCR boxes with shared `normalize_digit_box()` before perspective rectification. This lets a vertical OCR box representing a horizontal display row become a horizontal crop. Existing aspect bounds and the three-proposal cap remain. Tall fragments with fewer than five OCR digits are skipped so they do not consume recovery slots ahead of likely complete windows.
3. Fixed cropped-display transform handling in `analysis/cropped_odometer.py:686–705`: the crop now requests and unpacks transform metadata in the same function scope where it is recorded. `extract_decimal_wheel()` no longer references an undefined `diagnostics` name.
4. Added 7 focused tests, including a cp1252 stream test with Unicode OCR text and a short vertical-token guard.

Candidate scoring code, confidence thresholds, automatic correction, API contract, and Java code were not changed. Candidate generation can change which legacy trial wins.

## Targeted results

The final rerun covered only the 57 unique failed hashes in both shadow modes; all 114 requests returned HTTP 200 with JSON and no per-image exceptions. Exact numeric matches in this target set rose from 0/57 to 3/57, raw digit-string matches from 3/57 to 6/57, and digit-count matches from 17/57 to 19/57. Blank readings fell from 14/57 to 12/57; runtime exceptions fell from 1 to 0. The simulated false-accept count fell from 5 to 4/57. Shadow on/off semantic comparison excluding `processingTimeSec`: 0/57 mismatches.

The three exact label matches after the fix are `od51.jpg`, `od7.jpg`, and `odo_0159.jpg`; labels remain provisional/prior-source labels, not independently verified. Across the 50 previously correct labeled images, the final safeguard retained 50/50 exact readings.

Together, the labeled set is now 53/107 exact, compared with the Phase 7A baseline 50/107. This result depends on historical labels whose verification limits are described in Phase 7A; it is not held-out accuracy.

## Remaining errors

Four incorrect automatic acceptances remain in the failed set. `ODO V 22.jpg` still omits a final digit/decimal interpretation; `odo_0160.jpg` emits the correct raw digits but no decimal placement. The short vertical-fragment guard preserves `odo_0503.jpg`'s prior `39176` candidate rather than the worse `31976` candidate seen during an ungated experiment; decimal placement remains unresolved there. The full 43 wrong-reading group is not solved.
