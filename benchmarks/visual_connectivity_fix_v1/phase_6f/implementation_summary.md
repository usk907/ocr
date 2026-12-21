# Phase 6F implementation summary

Added `analysis/digit_count.py` with image-based vertical occupancy/edge count hypotheses (3–7 digits), ambiguity output, boundaries, pitch and polarity metadata. `visual_verification.verify_odometer_candidate` now compares OCR count and at most three bounded segmentation hypotheses, reports completeness/count disagreement and uncertainty, and retains OCR reading unchanged. Debug export (only with `OCR_VISUAL_DEBUG_DIR`) now writes polarity variants, projection, boundary overlay, count JSON, digit cell candidates, expected/best templates and reconstructions. A request-local content-hash cache reuses count/segmentation results only for identical pixels, dimensions, family and count; evaluation budget is 24 new segmentation calls per request.

All 131 tests pass (127 prior + 4 digit-count tests). Eight real reference images matched saved Phase 6E result fields and shadow-mode responses.
