import ast
import difflib
import time
import warnings
from pathlib import Path
from typing import Callable

from devarmor.schemas import (
    AuditRecord,
    DetectionResult,
    GraphStats,
    LocalizationResult,
    PatchResult,
    SourceArtifact,
    VerificationResult,
)


def compute_graph_stats(graph) -> GraphStats:
    et = graph.edge_type.tolist()
    return GraphStats(
        num_nodes=int(graph.num_nodes),
        num_edges=int(graph.num_edges),
        ast_edges=sum(1 for t in et if t in (0, 1)),
        dfg_edges=sum(1 for t in et if t == 2),
        cfg_edges=sum(1 for t in et if t == 3),
    )


def default_phase1_verifier(
    artifact: SourceArtifact,
    detection: DetectionResult,
    patch: PatchResult,
    build_graph_fn: Callable,
    detect_fn: Callable,
) -> VerificationResult:
    p_orig = detection.p_fused if detection.p_fused is not None else detection.p_gnn
    if patch.status != "PROPOSED" or not patch.patched_code:
        return VerificationResult(
            status="SKIPPED",
            p_before=p_orig,
            notes=f"Patch status: {patch.status}",
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(patch.patched_code)
    except SyntaxError as exc:
        return VerificationResult(
            status="REJECTED_SYNTAX",
            syntax_ok=False,
            p_before=p_orig,
            notes=str(exc),
        )

    g_after = build_graph_fn(patch.patched_code)
    if g_after is None:
        return VerificationResult(
            status="REJECTED_GRAPH_ERROR",
            syntax_ok=True,
            p_before=p_orig,
            notes="Patched code produced an empty or oversized graph.",
        )

    det_after: DetectionResult = detect_fn(patch.patched_code, g_after)
    p_new = det_after.p_fused if det_after.p_fused is not None else det_after.p_gnn
    if det_after.is_vulnerable:
        return VerificationResult(
            status="REJECTED_STILL_FLAGGED",
            syntax_ok=True,
            p_before=p_orig,
            p_after=p_new,
            notes="Detector still flags patched code as vulnerable.",
        )
    return VerificationResult(
        status="PRELIM_VERIFIED_RESCAN",
        syntax_ok=True,
        p_before=p_orig,
        p_after=p_new,
        notes="Syntax valid and score dropped below threshold (Docker PoC check queued for Phase 2).",
    )


def run_pipeline(
    artifact: SourceArtifact,
    build_graph_fn: Callable,
    detect_fn: Callable,
    localize_fn: Callable,
    patch_fn: Callable,
    verify_fn: Callable | None = None,
    out_dir: str = "artifacts/audit_records",
) -> AuditRecord:
    t0 = time.perf_counter()
    rec = AuditRecord(source_path=artifact.file_path, trigger=artifact.trigger)

    graph = build_graph_fn(artifact.code)
    if graph is None:
        rec.final_status = "ERROR"
        rec.extra["error"] = "Invalid Python syntax, empty graph, or >1500 AST nodes."
        rec.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        _save_audit(rec, out_dir)
        return rec
    rec.graph = compute_graph_stats(graph)

    det: DetectionResult = detect_fn(artifact.code, graph)
    rec.detection = det
    if not det.is_vulnerable:
        rec.final_status = "SAFE"
        rec.patch = PatchResult(status="SKIPPED_SAFE", strategy="none")
        p0 = det.p_fused if det.p_fused is not None else det.p_gnn
        rec.verification = VerificationResult(status="SKIPPED", p_before=p0, notes="Short-circuited as SAFE.")
        rec.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        _save_audit(rec, out_dir)
        return rec

    loc: LocalizationResult = localize_fn(artifact.code, graph, det.p_gnn)
    rec.localization = loc

    patch: PatchResult = patch_fn(artifact, loc)
    if patch.status == "PROPOSED" and patch.patched_code and not patch.unified_diff:
        patch.unified_diff = "\n".join(
            difflib.unified_diff(
                artifact.code.splitlines(),
                patch.patched_code.splitlines(),
                fromfile=f"a/{artifact.file_path}",
                tofile=f"b/{artifact.file_path}",
                lineterm="",
            )
        )
    rec.patch = patch

    verifier = verify_fn or default_phase1_verifier
    ver: VerificationResult = verifier(artifact, det, patch, build_graph_fn, detect_fn)
    rec.verification = ver
    rec.final_status = "PRELIM_FIXED" if ver.status == "PRELIM_VERIFIED_RESCAN" else "MANUAL_REVIEW"
    rec.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    _save_audit(rec, out_dir)
    return rec


def _save_audit(rec: AuditRecord, out_dir: str) -> None:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    stem = Path(rec.source_path).stem or "scan"
    (target / f"{stem}_audit.json").write_text(rec.to_json(), encoding="utf-8")
