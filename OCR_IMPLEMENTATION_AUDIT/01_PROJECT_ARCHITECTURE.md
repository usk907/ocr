# Local architecture

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

`main.py` defines FastAPI and `uvicorn.run("main:app", reload=False)`; this is the available service entry point. Actual launch command is unknown. `RapidOCR()` initializes at import time. `/health`, `/analyze`, `/v2/analyze` are registered. Registry and adapter are in `analysis/engine.py`; there is no separate active registry.py or quality.py: quality is `analysis/pipeline.py:assess`.

Default `/analyze`: reliability.py → parsers/odometer.py → decimal_wheel.py; region and cropped recovery reuse RapidOCR recognition. V2: DashboardAnalyzer → semantic grouping/dashboard.py → validation.py. Optional detector initialized once from runs/odo_detector/weights/best.onnx; this detector is used by V2, not the default reliability path.

analysis/additional_recovery is opt-in recovery; visual pipeline is shadow-gated; experiments contain independent model evaluation/training; training contains dataset preparation and annotation services; benchmarks contain historical results and copied source; backups/checkpoint modules are snapshots, not automatically current logic. tests and local_batch_test are offline tools. The complete file manifest is in report 16; function/import indexes supply module detail.

No Git repository exists at the workspace root; status/history unavailable. No assumptions about GitHub were used.


main.py:127-136
```python
def run_best_pass(
    img: np.ndarray,
    parser: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]],
    lighting: str,
    source=None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    if parser is parse_odometer:
        return read_dashboard(img, run_ocr, enhance_adaptive, lighting, ocr_engine.recognize_txt, source)
    detections = run_ocr(img)
    return detections, parser(detections) if parser else {"texts": [d["text"] for d in detections]}, "original"
```


analysis/engine.py:37-40
```python
    def get(self, name: str) -> Analyzer:
        if name not in self._analyzers:
            raise ValueError(f"Unsupported analysis_type: {name}")
        return self._analyzers[name]
```


Nested Git repositories exist at experiments/OdoOCR and training/external_datasets/Odometer_Detection. Both status outputs were clean at first and subsequent inspection; their last five commit subjects/hashes are in nested_git_evidence.json. This does not supply history for root production source. No remotes/credentials were reported.
