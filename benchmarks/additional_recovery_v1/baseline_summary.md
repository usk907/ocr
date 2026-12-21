# Phase A — Baseline Execution Summary

- Images processed: 31
- Successful requests (no unhandled exception): 31
- Execution errors: 0
- API `status == 'success'`: 19
- API `status == 'redo'`: 12
- Non-null `extractedData.odometer`: 17
- Null `extractedData.odometer`: 14
- Mean latency: 2.135s (max 3.237s)

## Per-Image Baseline Outputs

| Image | Status | Extracted | Candidate | Conf | Level | Pass | Latency(s) |
|---|---|---:|---:|---:|---|---|---:|
| od1.jpg | success | 161214 | 161214 | 0.94 | high | original_region | 2.9648 |
| od24.jpg | success | 19355 | 19355 | 0.79 | medium | rotated_180_day_glare_analog_deskew_0deg | 1.8975 |
| od44.jpg | redo | None | 290365 | 0.53 | low | rotated_90_cw | 2.1734 |
| od63.jpg | redo | None | None | None | None | original_day_glare | 2.4365 |
| od65.jpg | success | 77062 | 77062 | 0.83 | medium | rotated_90_cw | 1.3053 |
| od68.jpg | redo | None | None | None | None | rotated_90_ccw_day_glare | 1.475 |
| od8.jpg | success | 25686.8 | 25686.8 | 0.87 | medium | original | 0.3274 |
| od80.jpg | redo | None | 184555 | 0.501 | low | original_region | 2.0524 |
| od84.jpg | success | None | None | None | None | original_day_glare | 1.5321 |
| od92.jpg | redo | None | None | None | None | rotated_180 | 2.3182 |
| od97.jpg | success | 5516 | 5516 | 0.79 | medium | rotated_180_region | 2.1888 |
| ODO V 1.jpg | success | 14251.7 | 14251.7 | 0.742 | medium | rotated_90_ccw_day_glare | 2.6546 |
| ODO V 10.jpg | success | 80010 | 80010 | 0.83 | medium | rotated_180 | 2.8138 |
| ODO V 14.jpg | success | 390094 | 390094 | 0.83 | medium | rotated_90_cw | 1.1293 |
| ODO V 15.jpg | success | None | None | None | None | rotated_180_day_glare_analog_deskew_22.5deg | 2.3123 |
| ODO V 17.jpg | success | 6560 | 6560 | 0.79 | medium | rotated_180_day_glare_analog_deskew_0deg | 2.2887 |
| ODO V 21.jpg | success | 8504 | 8504 | 0.79 | medium | original_day_glare | 2.6907 |
| ODO V 29.jpg | redo | None | None | None | None | rotated_90_ccw_analog_deskew_0deg | 1.4146 |
| ODO V 3.jpg | redo | None | None | None | None | rotated_180_day_glare_analog_deskew_0deg | 2.5846 |
| ODO V 32.jpg | redo | None | None | None | None | original | 2.4197 |
| ODO V 38.jpg | redo | None | None | None | None | rotated_90_ccw | 2.7628 |
| ODO V 48.jpg | success | 4222 | 4222 | 0.79 | medium | rotated_90_cw | 2.3858 |
| ODO V 49.jpg | redo | None | 665516 | 0.65 | low | original_region | 2.0266 |
| ODO V 9.jpg | success | 92961 | 92961 | 0.83 | medium | rotated_90_ccw_region | 1.6028 |
| ODO VIK 015.jpg | redo | None | None | None | None | rotated_90_cw | 2.6206 |
| ODO VIK 032.jpg | success | 477492 | 477492 | 0.79 | medium | rotated_180 | 1.3519 |
| ODO VIK 036.jpg | success | 715486 | 715486 | 0.79 | medium | original | 1.5354 |
| ODO VIK 040.jpg | success | 1017 | 1017 | 0.79 | medium | rotated_90_cw_region | 2.2505 |
| ODO VIK 043.jpg | redo | None | None | None | None | rotated_90_ccw_analog_deskew_0deg | 3.2368 |
| ODO VIK 06.jpg | success | 126252 | 126252 | 0.805 | medium | rotated_90_cw_region | 2.9816 |
| ODO VIK 08.jpg | success | 256911 | 256911 | 0.899 | medium | original_region | 2.4595 |