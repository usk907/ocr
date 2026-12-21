# Existing versus proposed

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

Supplied experimental context only: YOLO26n validation mAP50 97.60%, independent mAP50 98.20%, mAP50–95 57.07%; custom878 images; initial20-image detection50%, cardinal rotations60%,5 low-confidence detections,3 undetected; fine angles sometimes wrong regions; detector-high sometimes upside down/speed ticks; OpenOCR fine-tuning separate. These figures were not independently reproduced and are not evidence of current local OCR accuracy. The denominator/overlap for the five low-confidence detections needs clarification.

| Concern | Existing implementation evidence | Proposed transfer |
|---|---|---|
| Orientation | Cardinal text passes, semantic labels and dial landmarks | Rank recognized upright content, retain rival orientations |
| Localization | OCR polygons and optional V2 display detector | YOLO proposals plus semantic validation |
| Tight rotated crop | Affine/perspective rectification | Preserve crop padding and transforms |
| Mechanical | Decimal-wheel visual evidence; optional phase model | Verify wheel scale after OpenOCR |
| Digital | Label/unit/exclusion and variant agreement | Reuse semantics; validate on digital holdout |
| Confidence | Heuristic evidence, conflicts, ceilings | Calibrate on labeled outcomes |
| Failure | Null/redo and separate tentative candidates | Preserve rejection and review policy |
| CPU | Cached sessions, bounded branches and batches | Compare end-to-end latency, not detector time only |

Recommended proposal, not implemented: image decode/native source → bounded cardinal orientation proposals → YOLO26n candidate boxes with invertible source transforms → padded crop and geometry-based rectification → OpenOCR raw/enhanced crops → existing semantic exclusions/ODO-TRIP/unit association → candidate grouping with family-aware agreement → mechanical decimal verification and optional validated wheel model → conflict/completeness confidence ceilings → existing endpoint serializer. Keep both existing API policies explicit; use a backend adapter only after confirming Java contract. Avoid selecting orientation or identity by detector score alone.

Evaluate detector threshold/box padding with recognition exact-match and false-accept rate, including upside-down displays, speed ticks, clocks, trip and undecodable images. Hold out visual-correlated groups, not only filenames. Calibrate confidence on a held-out labeled set. Add shadow comparison before any accepted-reading replacement. Preserve diagnostic candidates separately from accepted values.

YOLO26n-OBB necessity is unproven. Existing minAreaRect, affine and quadrilateral perspective correction can address tilted text when a usable candidate exists. Axis-aligned boxes need padding to avoid cutting tilted digits; OBB may help tight angled localization but does not solve 180° ambiguity, semantic identity or missed detection by itself. Run a controlled AABB+rectification versus OBB experiment on the same difficult images before deciding. No replacement of the working path is justified solely by supplied detector mAP.
