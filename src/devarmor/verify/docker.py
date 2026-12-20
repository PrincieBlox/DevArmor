import shutil
import tempfile
from pathlib import Path

from devarmor.schemas import DetectionResult, PatchResult, SourceArtifact, VerificationResult
from devarmor.verify.base import BaseVerifier
from devarmor.verify.sandbox import DockerSandboxAdapter


class DockerPocVerifier(BaseVerifier):
    """Phase 2 verifier proving orig_exploited, patch_blocked, and func_passed in Docker."""

    verification_mode = "phase2_docker_poc"

    def __init__(
        self,
        poc_dir: str | Path,
        sandbox: DockerSandboxAdapter | None = None,
    ) -> None:
        self.poc_dir = Path(poc_dir)
        self.sandbox = sandbox or DockerSandboxAdapter()
        self._tmp_dir: Path | None = None

    def _prepare(self, artifact: SourceArtifact, patch: PatchResult) -> None:
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="devarmor_poc_"))
        (self._tmp_dir / "orig.py").write_text(artifact.code, encoding="utf-8")
        (self._tmp_dir / "patched.py").write_text(patch.patched_code or "", encoding="utf-8")
        for script in ("exploit.py", "test_func.py"):
            src = self.poc_dir / script
            if src.is_file():
                shutil.copy2(src, self._tmp_dir / script)

    def _run_checks(
        self,
        artifact: SourceArtifact,
        detection: DetectionResult,
        patch: PatchResult,
        p_orig: float,
    ) -> VerificationResult:
        assert self._tmp_dir is not None
        exploit_script = self._tmp_dir / "exploit.py"
        func_script = self._tmp_dir / "test_func.py"
        if not exploit_script.is_file() or not func_script.is_file():
            return VerificationResult(
                status="SKIPPED",
                verification_mode=self.verification_mode,
                syntax_ok=True,
                p_before=p_orig,
                notes=f"Missing exploit.py or test_func.py in {self.poc_dir}.",
            )

        # exploit.py exits 0 when exploit SUCCEEDS (vulnerable), non-zero when blocked
        orig_out = self.sandbox.run(self._tmp_dir, "exploit.py", "orig.py")
        orig_exploited = orig_out.returncode == 0

        patch_exp_out = self.sandbox.run(self._tmp_dir, "exploit.py", "patched.py")
        patch_blocked = patch_exp_out.returncode != 0 and patch_exp_out.returncode not in (124, 127)

        # test_func.py exits 0 when legitimate behavior still passes
        func_out = self.sandbox.run(self._tmp_dir, "test_func.py", "patched.py")
        func_passed = func_out.returncode == 0

        if orig_exploited and patch_blocked and func_passed:
            return VerificationResult(
                status="VERIFIED_DOCKER_POC",
                verification_mode=self.verification_mode,
                syntax_ok=True,
                p_before=p_orig,
                orig_exploited=True,
                patch_blocked=True,
                func_passed=True,
                notes="Exploit succeeded on original, blocked on patch, and functional test passed.",
            )

        reasons = []
        if not orig_exploited:
            reasons.append(f"orig exploit did not reproduce (rc={orig_out.returncode})")
        if not patch_blocked:
            reasons.append(f"patch did not block exploit (rc={patch_exp_out.returncode})")
        if not func_passed:
            reasons.append(f"functional test failed (rc={func_out.returncode})")
        return VerificationResult(
            status="REJECTED_POC",
            verification_mode=self.verification_mode,
            syntax_ok=True,
            p_before=p_orig,
            orig_exploited=orig_exploited,
            patch_blocked=patch_blocked,
            func_passed=func_passed,
            notes="; ".join(reasons),
        )

    def _teardown(self) -> None:
        if self._tmp_dir and self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
        self._tmp_dir = None