import difflib
from dataclasses import dataclass, field
from typing import Any, Protocol

from devarmor.detectors.base import DetectorStrategy
from devarmor.graph_builder import AstToPyGAdapter
from devarmor.repair.llm import LlmClientAdapter
from devarmor.reporting.listeners import AuditListener
from devarmor.schemas import (
    AuditRecord,
    DetectionResult,
    LocalizationResult,
    PatchResult,
    SourceArtifact,
    VerificationResult,
)
from devarmor.verify.base import BaseVerifier


@dataclass
class AuditContext:
    """Mutable state passed down the Chain of Responsibility."""

    artifact: SourceArtifact
    graph: Any | None = None
    detection: DetectionResult | None = None
    localization: LocalizationResult | None = None
    patch: PatchResult | None = None
    verification: VerificationResult | None = None
    final_status: str = "PENDING"
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> AuditRecord:
        return AuditRecord(
            source_path=self.artifact.file_path,
            detection=self.detection,
            localization=self.localization,
            patch=self.patch,
            verification=self.verification,
            final_status=self.final_status,
        )


class PipelineHandler(Protocol):
    def set_next(self, handler: "PipelineHandler") -> "PipelineHandler": ...
    def handle(self, ctx: AuditContext) -> AuditContext: ...


class BaseHandler:
    """Abstract base for Chain of Responsibility handlers."""

    def __init__(self) -> None:
        self._next: PipelineHandler | None = None

    def set_next(self, handler: PipelineHandler) -> PipelineHandler:
        self._next = handler
        return handler

    def handle(self, ctx: AuditContext) -> AuditContext:
        proceed = self._process(ctx)
        if proceed and self._next is not None:
            return self._next.handle(ctx)
        return ctx

    def _process(self, ctx: AuditContext) -> bool:
        return True


class ParseHandler(BaseHandler):
    """Translates Python source into a PyG Data graph (skipped if detector needs no graph)."""

    def __init__(self, adapter: AstToPyGAdapter | None = None, require_graph: bool = True) -> None:
        super().__init__()
        self.adapter = adapter or AstToPyGAdapter()
        self.require_graph = require_graph

    def _process(self, ctx: AuditContext) -> bool:
        ctx.graph = self.adapter.adapt(ctx.artifact.code)
        if self.require_graph and ctx.graph is None:
            ctx.final_status = "SKIPPED_PARSE_ERROR"
            ctx.error = "Source could not be parsed or exceeded max_nodes."
            return False
        return True


class DetectHandler(BaseHandler):
    """Runs the configured DetectorStrategy."""

    def __init__(self, detector: DetectorStrategy) -> None:
        super().__init__()
        self.detector = detector

    def _process(self, ctx: AuditContext) -> bool:
        det = self.detector.detect(ctx.artifact.code, ctx.graph)
        ctx.detection = det
        if not det.is_vulnerable:
            ctx.final_status = "CLEAN"
            return True
        return True


class LocalizeHandler(BaseHandler):
    """Runs GNNExplainer localization when a vulnerable finding and explainer facade exist."""

    def __init__(self, localizer: Any | None = None) -> None:
        super().__init__()
        self.localizer = localizer

    def _process(self, ctx: AuditContext) -> bool:
        if not (ctx.detection and ctx.detection.is_vulnerable):
            return True
        if self.localizer is None or ctx.graph is None:
            return True
        ctx.localization = self.localizer.localize(
            ctx.artifact.code, ctx.graph, ctx.detection.p_gnn
        )
        return True


class RepairHandler(BaseHandler):
    """Requests a candidate patch from LlmClientAdapter and builds a unified diff."""

    def __init__(self, repairer: LlmClientAdapter | None = None) -> None:
        super().__init__()
        self.repairer = repairer

    def _process(self, ctx: AuditContext) -> bool:
        if not (ctx.detection and ctx.detection.is_vulnerable):
            return True
        if self.repairer is None:
            ctx.final_status = "DETECTED_NO_REPAIR"
            return True
        patch = self.repairer.generate_patch(ctx.artifact, ctx.localization)
        if patch.patched_code:
            diff_lines = difflib.unified_diff(
                ctx.artifact.code.splitlines(keepends=True),
                patch.patched_code.splitlines(keepends=True),
                fromfile=f"a/{ctx.artifact.file_path}",
                tofile=f"b/{ctx.artifact.file_path}",
            )
            patch.unified_diff = "".join(diff_lines)
        ctx.patch = patch
        return True


class VerifyHandler(BaseHandler):
    """Runs the configured BaseVerifier Template Method."""

    def __init__(self, verifier: BaseVerifier | None = None) -> None:
        super().__init__()
        self.verifier = verifier

    def _process(self, ctx: AuditContext) -> bool:
        if not (ctx.detection and ctx.detection.is_vulnerable):
            return True
        if self.verifier is None or ctx.patch is None:
            ctx.final_status = "ESCALATED_UNVERIFIED"
            return True
        ver = self.verifier.verify(ctx.artifact, ctx.detection, ctx.patch)
        ctx.verification = ver
        if ver.status in {"VERIFIED_DOCKER_POC", "PRELIM_VERIFIED_RESCAN"}:
            ctx.final_status = ver.status
        else:
            ctx.final_status = f"ESCALATED_{ver.status}"
        return True


class NotifyHandler(BaseHandler):
    """Broadcasts the final AuditRecord to all registered Observer listeners."""

    def __init__(self, listeners: list[AuditListener] | None = None) -> None:
        super().__init__()
        self.listeners = listeners or []

    def _process(self, ctx: AuditContext) -> bool:
        record = ctx.to_record()
        for listener in self.listeners:
            listener.on_record(record)
        return True


def build_default_pipeline(
    detector: DetectorStrategy,
    localizer: Any | None = None,
    repairer: LlmClientAdapter | None = None,
    verifier: BaseVerifier | None = None,
    listeners: list[AuditListener] | None = None,
    require_graph: bool = True,
) -> PipelineHandler:
    """Assembles the standard Parse -> Detect -> Localize -> Repair -> Verify -> Notify chain."""
    head = ParseHandler(require_graph=require_graph)
    (
        head.set_next(DetectHandler(detector))
        .set_next(LocalizeHandler(localizer))
        .set_next(RepairHandler(repairer))
        .set_next(VerifyHandler(verifier))
        .set_next(NotifyHandler(listeners))
    )
    return head