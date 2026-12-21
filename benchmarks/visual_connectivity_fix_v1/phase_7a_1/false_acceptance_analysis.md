# Incorrect automatic acceptance analysis

Five of 107 labeled records met the local simulated acceptance proxy while their numeric outputs disagreed with the expected value. All five have high OCR confidence; the acceptance predicate was redo false + odometer emitted + requiresReview false. This is a local approximation, not a Java integration result. Labels are provisional or prior labels with verification provenance unavailable.

| Image | Expected label | Accepted output | OCR confidence / level | Selected trial | Label status |
|---|---:|---:|---|---|---|
| `od1.jpg` | 15121.4 | 161214 | 0.94 / high | original_region | provisional: source manual_verification=False |
| `odo_0139.jpg` | 60452.1 | 60452 | 0.97 / high | original_region | previously recorded: independent verification status unavailable |
| `odo_0159.jpg` | 15926.1 | 159261 | 0.926 / high | rotated_90_ccw_region | previously recorded: independent verification status unavailable |
| `odo_0309.jpg` | 44521.1 | 44521 | 0.952 / high | original | previously recorded: independent verification status unavailable |
| `odo_0504.jpg` | 39221.1 | 39221 | 0.97 / high | original_night_lift | previously recorded: independent verification status unavailable |

Captured shadow visual results for these items remain diagnostic and do not affect API selection. Recommended follow-up is evidence-gated evaluation on independently labeled windows and false-acceptance reporting; do not use these provisional labels as runtime inputs.
