# Performance

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

RapidOCR and detector initialized once; V2 uses recognition lock; detector DNN lock; wheels session lru_cache(1), hash-verified, CPU thread limits and request crop cache, max3 calls. Full/adaptive evidence grouping prevents multiplying independent support. Conditional enhancement and sufficient() bound work. Direct recognition batches avoid rerunning text detection on each polygon crop. Width caps and original-resolution retention are path-specific. /v2 threadpool moves processing out of async handler; default /analyze invokes synchronous OCR from its async function, with no equivalent threadpool around run_best_pass.

Fetch timeout15 seconds is not an end-to-end OCR timeout. Additional recovery's2.8-second deadline is cooperative. Quality assesses Laplacian variance and pixel fractions≥250/≤10; report-only metrics are not universal rejection gates. Numerous flush=True diagnostics may add overhead when enabled; diagnostics module controls printing.

YOLO/OpenOCR can avoid repeat full-image text detection: propose display crops once per tested orientation, then recognize bounded corrected variants. Preserve native pixels and batch crops; cache crop hashes and reuse sessions. Benchmark detection, rectification, recognition and validation separately; no speedup factor can be claimed from static review. Existing benchmark reports are historical, not fresh execution results.


analysis/pipeline.py:57-66
```python
def assess(image):
    """Compute basic brightness, sharpness, and clipping metrics for an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        'meanBrightness': round(float(gray.mean()), 2),
        'laplacianVariance': round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        'brightPixelFraction': round(float(np.mean(gray >= 250)), 4),
        'darkPixelFraction': round(float(np.mean(gray <= 10)), 4),
        'lightingHeuristic': 'night' if gray.mean() < 75 else 'day',
    }
```


analysis/diagnostics.py:7-23
```python
def diagnostic_print(*values, sep=" ", end="\n", file=None, flush=False):
    """Write diagnostics without letting unsupported Unicode break OCR.

    Recognition values are never changed. If the configured text stream cannot
    encode a diagnostic, only the emitted representation is escaped. Other
    stream errors are allowed to propagate.
    """
    stream = file if file is not None else sys.stdout
    message = sep.join(str(value) for value in values) + end
    try:
        stream.write(message)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or locale.getpreferredencoding(False) or "utf-8"
        safe_message = message.encode(encoding, errors="backslashreplace").decode(encoding)
        stream.write(safe_message)
    if flush:
        stream.flush()
```


## Historical evidence, not fresh validation

benchmarks/additional_recovery_v1/baseline_summary.md:1-12 records31 images,31 completed requests,19 success,12 redo,17 non-null odometers,14 null; mean2.135s,max3.237s. Success count differs from odometer-present count. Ground truth correctness is not established by these counters. benchmarks/visual_integration_audit/audit_summary.md:1-15 records104 historical tests passed and restricted old shadow wiring; current reliability.py contains expanded provenance/shadow pooling, so that older connectivity description must not override current source. Diagnostics always attempts writing and catches UnicodeEncodeError; it has no enable flag (analysis/diagnostics.py:8-31).

