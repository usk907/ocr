# Candidate selection and budgets

`analysis/visual_pipeline.py:20-78` defines request-wide limits (defaults: 4 distinct readings, 2 proposals each, 8 candidate-window pairs), sequential iteration and winner-first ordering. `select_diagnostic_candidates` discards candidates without valid provenance and deduplicates same reading/window under a shared parent. Different readings from a shared physical box are retained. Trial collection is in `analysis/reliability.py:1060+`; legacy ranking is untouched. Per-window family comparison remains bounded by two families.

Debug output is opt-in through `OCR_VISUAL_DEBUG_DIR`; default unset means no image artifacts. Template caches remain shared LRU caches.
