# Baseline Execution Diagnostics

- Runner: `benchmarks/additional_recovery_v1/run_baseline.py` (reusing direct `main.analyze_image` invocation pattern from `benchmarks/faulty_odo_analysis/run.py`)
- Env flags forced OFF: `OCR_VISUAL_SHADOW=0`, `OCR_VISUAL_ADAPTIVE=0`, `OCR_EXPERIMENTAL_RANKING=0`, `OCR_ADDITIONAL_RECOVERY=0`, `OCR_ADDITIONAL_RECOVERY_SHADOW=0`
- Total images queued: 31
- Completed without exception: 31
- Execution errors: 0
- Cropped-odometer fallback triggered: 14
- Mean wall latency: 2.135s (max 3.237s)