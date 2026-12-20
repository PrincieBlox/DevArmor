import ast
import warnings
from abc import ABC, abstractmethod

from devarmor.schemas import DetectionResult, PatchResult, SourceArtifact, VerificationResult


class BaseVerifier(ABC):
    """Template Method fixing verification lifecycle: prepare -> syntax -> checks -> teardown."""

    verification_mode: str = "base"

    def verify(
        self,
        artifact: SourceArtifact,
        detection: DetectionResult,
        patch: PatchResult,
    ) -> VerificationResult:
        p_orig = detection.p_fused if detection.p_fused is not None else detection.p_gnn
        if patch.status != "PROPOSED" or not patch.patched_code:
            return VerificationResult(
                status="SKIPPED",
                verification_mode=self.verification_mode,
                p_before=p_orig,
                notes=f"Patch status: {patch.status}",
            )

        self._prepare(artifact, patch)
        try:
            syntax_ok, syntax_err = self._check_syntax(patch.patched_code)
            if not syntax_ok:
                return VerificationResult(
                    status="REJECTED_SYNTAX",
                    verification_mode=self.verification_mode,
                    syntax_ok=False,
                    p_before=p_orig,
                    notes=syntax_err,
                )
            return self._run_checks(artifact, detection, patch, p_orig)
        finally:
            self._teardown()

    def _prepare(self, artifact: SourceArtifact, patch: PatchResult) -> None:
        return None

    def _check_syntax(self, code: str) -> tuple[bool, str]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(code)
            return True, ""
        except SyntaxError as exc:
            return False, str(exc)

    @abstractmethod
    def _run_checks(
        self,
        artifact: SourceArtifact,
        detection: DetectionResult,
        patch: PatchResult,
        p_orig: float,
    ) -> VerificationResult: ...

    def _teardown(self) -> None:
        return None