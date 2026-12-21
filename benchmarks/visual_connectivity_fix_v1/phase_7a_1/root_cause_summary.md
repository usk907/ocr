# Root cause summary

The targeted set contains **57 unique SHA-256 images** from 43 wrong nonblank labels, 14 blank labels, and one exception (od7 is already in the blank group). Five false acceptances are a subset of the 43. All reference labels are prior-source labels, not independently validated during this investigation.

## Observable failure classes

| Highest-priority observed class | Images | Interpretation |
|---|---:|---|
| Incorrect automatic acceptance | 5 | Emitted wrong numeric result passed the local simulated acceptance predicate. |
| Incorrect high confidence (overlapping) | 10 | Incorrect nonblank result with confidence >= 0.85; includes the 5 false acceptances. |
| Decimal-only raw-digit match | 2 | OCR digits match the recorded label but emitted numeric placement differs. |
| Missing/additional digit count | 23 | Output digit count differs from label; localization vs recognition cause is not individually proven. |
| Same-count digit recognition mismatch | 13 | Count matches but reading does not; template vs OCR model cause is not isolated. |
| Blank/redo | 13 | No numeric value. Includes od7? The exception is assigned its own top-level stage below. |
| Runtime exception | 1 | od7 console encoding failure (see dedicated report). |

The stage field is a mutually exclusive prioritization for triage; the high-confidence flag is a separate overlapping property. The one blank reading that is also an exception is assigned the exception stage.

## Shared diagnostic signals

- Captured rank logs contain a matching raw digit sequence for 15/57 target entries. This is a text-log proxy; it does not establish that the candidate belongs to the correct physical display.
- Targeted visual results were 44 uncertain, 3 incomplete segmentation, and 2 digit disagreement across the failed set. Shadow mode did not alter the API response.
- The common unresolved layer is candidate-to-display evidence: rank strings lack structured physical-window identity, and most failed cases cannot be assigned confidently to localization, segmentation, OCR character confusion, or decimal interpretation without manual reviewed crops.
- The strongest specific evidence is od51: correct six-digit crop exists; template matching is unreliable; a region reading ranks above the full-frame clockwise candidate.
- `od7.jpg` is a separate platform log-encoding defect.

The detailed per-image diagnosis and evidence limitations are in `failure_stage_analysis.csv` and `structured_candidates.jsonl`. The category counts are symptom classifications, not causal labels for the provisional dataset.
