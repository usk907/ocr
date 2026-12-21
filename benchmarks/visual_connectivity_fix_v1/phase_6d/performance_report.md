# Performance and memory

Eight paired local API runs (shadow off/on) show semantic equality. Wall-time deltas vary and are not a reliable isolated overhead measure. `visual_pipeline` now measures localization and verifier durations separately per diagnostic result. Crops are no longer attached to Trials when mode is off; when on, at most the bounded existing region proposals are retained and only reduced crops, not source full-frame copies. Exact RSS peak was not measured. No AWS claim.
