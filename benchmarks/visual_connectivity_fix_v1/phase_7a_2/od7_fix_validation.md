# od7.jpg fix validation

Before the fix, Unicode OCR text reached a diagnostic `print()` in `region_trials()` and raised `UnicodeEncodeError` on the Windows cp1252 stream. `diagnostic_print()` now emits an escaped diagnostic form while leaving the OCR string intact. The request then exposed a second defect: `extract_decimal_wheel()` referenced an out-of-scope `diagnostics` variable, so transform metadata was removed from that helper, while `read_cropped_odometer()` now requests and unpacks its own crop transform.

Final `/analyze` request: HTTP 200, `application/json`, reading `60844.8`, confidence 0.866, `requiresReview=true`, `redoRequired=false`. The value matches the saved label `60844.8`; the label source marks manual verification false, so this is a match to a provisional label, not independently confirmed correctness. No automatic acceptance was implied.

Regression coverage writes Unicode OCR text through a strict cp1252 `TextIOWrapper`, verifies the escaped console diagnostic, verifies OCR value remains unchanged, and verifies unrelated stream `OSError` is not swallowed.
