import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol
from dataclasses import asdict

from devarmor.schemas import AuditRecord


class AuditListener(Protocol):
    """Observer interface reacting to each completed AuditRecord."""

    def on_record(self, record: AuditRecord) -> None: ...


class ConsoleListener:
    """Human-readable terminal summary observer."""

    def on_record(self, record: AuditRecord) -> None:
        det = record.detection
        ver = record.verification
        score_str = f"p_fused={det.p_fused:.3f}" if det and det.p_fused is not None else "n/a"
        ver_str = ver.status if ver else "SKIPPED"
        print(f"[DevArmor] {record.source_path} | {score_str} | ver={ver_str} | final={record.final_status}")


class JsonlAuditListener:
    """Append-only JSONL audit sink for reproducibility and ablation tracking."""

    def __init__(self, path: str | Path = "artifacts/audit_records/audit.jsonl") -> None:
        self.path = Path(path)

    def on_record(self, record: AuditRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(record)
        payload.setdefault("logged_at", datetime.now(timezone.utc).isoformat())
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, default=str) + "\n")


class SarifListener:
    """Minimal SARIF 2.1.0 writer for GitHub Code Scanning integration."""

    def __init__(self, path: str | Path = "artifacts/audit_records/results.sarif") -> None:
        self.path = Path(path)
        self._results: list[dict] = []

    def on_record(self, record: AuditRecord) -> None:
        if not (record.detection and record.detection.is_vulnerable):
            return
        start_line = 1
        if record.localization and record.localization.flagged_lines:
            start_line = max(1, min(record.localization.flagged_lines))
        self._results.append(
            {
                "ruleId": "DEVARMOR-VULN-001",
                "level": "error" if record.final_status.startswith("ESCALATED") else "warning",
                "message": {
                    "text": f"DevArmor detected vulnerability ({record.final_status}) in {record.source_path}."
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": record.source_path},
                            "region": {"startLine": start_line},
                        }
                    }
                ],
            }
        )
        self._flush()

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sarif = {
            "version": "2.1.0",
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "runs": [
                {
                    "tool": {"driver": {"name": "DevArmor", "version": "0.2.0", "rules": []}},
                    "results": self._results,
                }
            ],
        }
        self.path.write_text(json.dumps(sarif, indent=2), encoding="utf-8")


class UnresolvedEscalationListener:
    """Flags any record that could not be verified as clean for human review."""

    def __init__(self, path: str | Path = "artifacts/audit_records/escalations.jsonl") -> None:
        self.path = Path(path)

    def on_record(self, record: AuditRecord) -> None:
        if not record.final_status.startswith("ESCALATED"):
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "source_path": record.source_path,
            "final_status": record.final_status,
            "flagged_lines": record.localization.flagged_lines if record.localization else [],
            "notes": record.verification.notes if record.verification else "",
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")