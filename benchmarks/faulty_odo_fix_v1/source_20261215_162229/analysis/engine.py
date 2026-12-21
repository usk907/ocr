"""OCR recognition engine adapter and analyzer registry."""
from threading import Lock
from typing import Protocol


class RecognitionEngine(Protocol):
    def recognize(self, image) -> list[dict]: ...


class RapidOCRAdapter:
    """Reuse the loaded local engine, serialized for ONNX session safety."""

    def __init__(self, recognize):
        self._recognize = recognize
        self._lock = Lock()

    def recognize(self, image):
        with self._lock:
            return self._recognize(image)


class Analyzer(Protocol):
    def analyze(self, image) -> dict: ...


class AnalyzerRegistry:
    """Registry mapping analysis_type names to analyzer instances."""

    def __init__(self):
        self._analyzers = {}

    def register(self, name: str, analyzer: Analyzer):
        if name in self._analyzers:
            raise ValueError(f"Analyzer already registered: {name}")
        self._analyzers[name] = analyzer

    def get(self, name: str) -> Analyzer:
        if name not in self._analyzers:
            raise ValueError(f"Unsupported analysis_type: {name}")
        return self._analyzers[name]
