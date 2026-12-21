# Phase 6E implementation summary

Added bounded, sequential multi-candidate shadow diagnostics in `analysis/visual_pipeline.py` and connected existing `Trial` evidence in `analysis/reliability.py`. The legacy winner is prioritized. Defaults cap distinct readings at 4, proposals per candidate at 2, candidate-window pairs at 8, and family checks at two per pair. Duplicate same-reading physical-window variants are removed; differing readings from the same box remain eligible. Verification exceptions remain isolated; no candidate can modify API results. Debug artifacts require `OCR_VISUAL_DEBUG_DIR`.

All 127 tests pass. Eight reference images matched Phase 6D semantic baseline with both modes.
