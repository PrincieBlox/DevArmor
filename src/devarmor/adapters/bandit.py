import json
import os
import subprocess
import sys
import tempfile

from devarmor.schemas import DetectionResult


class BanditAdapter:
    """Adapter normalizing Bandit CLI JSON output into DevArmor DTOs."""

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout

    def scan(self, code: str) -> dict:
        fd, tmp_path = tempfile.mkstemp(suffix=".py", text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(code)
            proc = subprocess.run(
                [sys.executable, "-m", "bandit", "-f", "json", "-q", tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            return json.loads(proc.stdout) if proc.stdout.strip() else {"results": []}
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            return {"results": [], "error": str(exc)}
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def to_finding(self, raw: dict, threshold: float = 0.5) -> DetectionResult:
        issues = raw.get("results") or []
        score = 1.0 if issues else 0.0
        return DetectionResult(
            model_name="Bandit-Static",
            p_gnn=score,
            p_bert=None,
            p_fused=score,
            is_vulnerable=bool(score >= threshold),
            threshold=threshold,
        )