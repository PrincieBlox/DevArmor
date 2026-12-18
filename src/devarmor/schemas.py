from dataclasses import asdict, dataclass, field
import json
from typing import Any


@dataclass
class SourceArtifact:
    file_path: str
    code: str
    trigger: str = "cli"  # "cli" in Phase 1; "github_pr" in Phase 2


@dataclass
class GraphStats:
    num_nodes: int
    num_edges: int
    ast_edges: int
    dfg_edges: int
    cfg_edges: int = 0  # Populated in Phase 2


@dataclass
class DetectionResult:
    model_name: str
    p_gnn: float
    is_vulnerable: bool
    threshold: float = 0.5
    p_bert: float | None = None   # Frozen GraphCodeBERT + LogReg
    p_fused: float | None = None  # Hybrid Fusion Gate


@dataclass
class LocalizationResult:
    method: str
    flagged_lines: list[int]
    line_scores: dict[int, float]
    localized_code: str


@dataclass
class PatchResult:
    status: str  # "PROPOSED" | "SKIPPED_NO_API_KEY" | "SKIPPED_SAFE" | "ERROR"
    strategy: str
    patched_code: str | None = None
    unified_diff: str = ""
    error: str | None = None


@dataclass
class VerificationResult:
    status: str  # "PRELIM_VERIFIED_RESCAN" | "REJECTED_SYNTAX" | "REJECTED_STILL_FLAGGED" | "REJECTED_GRAPH_ERROR" | "SKIPPED"
    verification_mode: str = "phase1_syntax_and_gnn_rescan"  # "phase2_docker_poc" later
    syntax_ok: bool = False
    p_before: float | None = None
    p_after: float | None = None
    orig_exploited: bool | None = None   # Phase 2 Docker PoC
    patch_blocked: bool | None = None    # Phase 2 Docker PoC
    func_passed: bool | None = None      # Phase 2 Docker PoC
    notes: str = ""


@dataclass
class AuditRecord:
    schema_version: str = "1.0"
    phase: str = "phase1_prototype"
    source_path: str = ""
    trigger: str = "cli"
    latency_ms: float = 0.0
    final_status: str = "SAFE"  # "SAFE" | "PRELIM_FIXED" | "MANUAL_REVIEW" | "ERROR"
    graph: GraphStats | None = None
    detection: DetectionResult | None = None
    localization: LocalizationResult | None = None
    patch: PatchResult | None = None
    verification: VerificationResult | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
