from typing import Any, Protocol

from devarmor.schemas import DetectionResult


class DetectorStrategy(Protocol):
    """Strategy interface allowing all baselines and ML models to swap cleanly."""

    name: str

    def detect(self, code: str, graph: Any | None = None) -> DetectionResult: ...