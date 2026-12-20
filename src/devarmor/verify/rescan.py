from typing import Callable

from devarmor.schemas import DetectionResult, PatchResult, SourceArtifact, VerificationResult
from devarmor.verify.base import BaseVerifier


class RescanVerifier(BaseVerifier):
    """Phase 1 concrete verifier: AST syntax check + graph rebuild + score-drop rescan."""

    verification_mode = "phase1_syntax_and_gnn_rescan"

    def __init__(self, build_graph_fn: Callable, detect_fn: Callable) -> None:
        self._build_graph_fn = build_graph_fn
        self._detect_fn = detect_fn

    def _run_checks(
        self,
        artifact: SourceArtifact,
        detection: DetectionResult,
        patch: PatchResult,
        p_orig: float,
    ) -> VerificationResult:
        g_after = self._build_graph_fn(patch.patched_code)
        if g_after is None:
            return VerificationResult(
                status="REJECTED_GRAPH_ERROR",
                verification_mode=self.verification_mode,
                syntax_ok=True,
                p_before=p_orig,
                notes="Patched code produced an empty or oversized graph.",
            )

        det_after: DetectionResult = self._detect_fn(patch.patched_code, g_after)
        p_new = det_after.p_fused if det_after.p_fused is not None else det_after.p_gnn
        if det_after.is_vulnerable:
            return VerificationResult(
                status="REJECTED_STILL_FLAGGED",
                verification_mode=self.verification_mode,
                syntax_ok=True,
                p_before=p_orig,
                p_after=p_new,
                notes="Detector still flags patched code as vulnerable.",
            )
        return VerificationResult(
            status="PRELIM_VERIFIED_RESCAN",
            verification_mode=self.verification_mode,
            syntax_ok=True,
            p_before=p_orig,
            p_after=p_new,
            notes="Syntax valid and risk score dropped below threshold.",
        )