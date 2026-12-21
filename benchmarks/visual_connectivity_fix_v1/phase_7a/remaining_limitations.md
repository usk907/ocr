# Remaining limitations

- Original `Faulty Odo.zip` was not located. Local datasets contain 82 customer faulty images and 796 raw images; prior validation label file has 128 rows, not a separate locally recoverable image bundle.
- Only 107 nonempty legacy label matches could be linked to the 878 files. Labels were not independently re-read. No untouched held-out split exists.
- `od7.jpg` raises JSON decoding exception in both modes; benchmark continues. `od7.webp` and `odo1.jfif` were not found.
- Candidate outputs are not serialized structurally. `[OCR-RANK]` strings provide an incomplete proxy; candidate availability classes B–H and oracle bounds cannot be reliably adjudicated automatically.
- Captured visual result fragments include diagnostics but do not expose enough aligned ground truth to score visual accuracy, false agreement, reliable-digit precision, template confusion, or threshold performance. A digit confusion matrix is unavailable.
- No per-condition annotations exist for night, glare, blur, crop, tilt, occlusion, etc. Family labels are sparse and inherited from prior records.
- Benchmark output lacks repeat-subset controls and phase-level timings for localization, segmentation, digit-count and decimal subroutines.
- Process peak memory and retained-image memory were not instrumented. Local numbers are not AWS measurements.
- Simulated acceptance is not an actual TrackerPal Java test.
