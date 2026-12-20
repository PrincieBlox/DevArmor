import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunOut:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class DockerSandboxAdapter:
    """Adapter executing untrusted PoC checks inside a locked-down Docker container."""

    def __init__(
        self,
        image: str = "python:3.12-slim",
        timeout_sec: int = 15,
        memory: str = "256m",
    ) -> None:
        self.image = image
        self.timeout_sec = timeout_sec
        self.memory = memory

    def build_command(self, workdir: Path, script_name: str, target_module: str) -> list[str]:
        return [
            "docker", "run", "--rm",
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:size=64m,noexec,nosuid",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", "64",
            "--memory", self.memory,
            "--user", "65534:65534",
            "-e", f"DEVARMOR_TARGET=/work/{target_module}",
            "-v", f"{workdir.resolve()}:/work:ro",
            self.image,
            "python", f"/work/{script_name}",
        ]

    def run(self, workdir: Path, script_name: str, target_module: str) -> RunOut:
        cmd = self.build_command(workdir, script_name, target_module)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
            )
            return RunOut(proc.returncode, proc.stdout, proc.stderr, timed_out=False)
        except subprocess.TimeoutExpired as exc:
            return RunOut(
                returncode=124,
                stdout=(exc.stdout or ""),
                stderr="Container execution timed out.",
                timed_out=True,
            )
        except FileNotFoundError:
            return RunOut(127, "", "docker binary not found on PATH.", timed_out=False)