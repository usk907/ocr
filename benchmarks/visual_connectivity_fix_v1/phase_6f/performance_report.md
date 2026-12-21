# Performance report

Eight paired API regressions are recorded. Wall time varies; total shadow overhead cannot be isolated from OCR noise. Per-result localization and verifier durations are logged; request-local SHA-256 and segmentation hypotheses add CPU work. Segmentation evaluation is capped at 24 new calls/request and shares same-pixel results. Cache hits are recorded per verifier result. Peak memory was not measured reliably; no AWS performance claim.
