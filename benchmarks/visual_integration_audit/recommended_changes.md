# Recommended changes (approval required before implementation)

1. Add immutable provenance per Trial: exact pixel frame reference/index, orientation, crop bounds, resize scale, affine/perspective transform; release frame buffers after request.
2. Invoke shadow analysis over the selected trial’s exact image/crop and its exact detections before cropped fallback early return; ensure transformed frame/box coordinate pairing.
3. Normalize reading direction using display orientation evidence, not box rotation alone.
4. Let localization propose windows independently from candidate OCR count; explicitly report incomplete/ambiguous segmentation.
5. Compare all 0–9 references against observed masks, retain alternative hypotheses and margins; calibrate thresholds on independent real images.
6. Add decimal wheel and point evidence models, separate from OCR text and template score.
7. Expand regression tests for all orientations, rotated/cropped/deskew/recovery coordinate cases and no-reading path.
8. Only then consider correction behind explicit opt-in, after shadow-mode accuracy/latency/memory evaluation on representative labeled data.
