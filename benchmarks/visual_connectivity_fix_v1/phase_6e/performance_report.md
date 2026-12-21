# Performance report

Eight real image pairs were run. API semantic responses were equal across shadow modes and matched the Phase 6D baseline. Total request timings range roughly 0.7–2.5 seconds per request; pair deltas vary and include negative values from OCR/runtime noise. The od51 isolated shadow run reports 8 candidate-window pairs and per-result verification durations around hundredths of a second; exact summarized totals are in the log and CSV. Localization and verifier stage fields are now emitted. Peak RSS and retained crop bytes were not reliably measured. No AWS performance claim.
