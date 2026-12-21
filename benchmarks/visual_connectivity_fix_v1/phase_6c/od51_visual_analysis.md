# od51 Phase 6C visual analysis

An isolated diagnostic pass ran OCR on all four full frames; it did not alter `read_dashboard` selection. Results are tabulated in `orientation_coverage.csv`. Production winner remains `rotated_180_region`, which is explicitly unsupported in Phase 6C. Visual verification is eligible only for full-family candidate frames. The diagnostic pass records candidate-localization outcomes where a parsed reading existed. Any visual result is evidence about digit appearance only; mechanical decimal wheel placement remains unverified (`decimalVerified=false`).
