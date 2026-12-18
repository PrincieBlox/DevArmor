import argparse
import json
import sys
from pathlib import Path

from devarmor.detector import DevArmorDetector, phase1_stub_patch
from devarmor.graph_builder import code_to_graph
from devarmor.pipeline import run_pipeline
from devarmor.schemas import SourceArtifact


def cmd_info(args: argparse.Namespace) -> int:
    art_dir = Path(args.artifacts)
    cfg_path = art_dir / "model_config.json"
    metrics_path = art_dir / "metrics_summary.csv"

    print("=== DevArmor Phase 1 Artifact Summary ===")
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for k, v in cfg.items():
            print(f"  {k:<15}: {v}")
    else:
        print(f"  ERROR: Missing {cfg_path}")
        return 1

    if metrics_path.exists():
        print("\n--- Holdout Test Metrics (metrics_summary.csv) ---")
        print(metrics_path.read_text(encoding="utf-8").strip())
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    target = Path(args.file)
    if not target.is_file():
        print(f"ERROR: File not found: {target}", file=sys.stderr)
        return 1

    code = target.read_text(encoding="utf-8")
    detector = DevArmorDetector(
        artifacts_dir=args.artifacts,
        threshold=args.threshold,
        top_k=args.top_k,
        explainer_epochs=args.explainer_epochs,
    )
    artifact = SourceArtifact(file_path=str(target), code=code, trigger="cli")

    rec = run_pipeline(
        artifact=artifact,
        build_graph_fn=lambda src: code_to_graph(src, max_nodes=detector.max_nodes),
        detect_fn=detector.detect,
        localize_fn=detector.localize,
        patch_fn=phase1_stub_patch,
        out_dir=args.out,
    )

    print("=== DevArmor Phase 1 Scan ===")
    print(f"Target       : {rec.source_path}")
    print(f"Schema/Phase : v{rec.schema_version} / {rec.phase}")
    if rec.graph is not None:
        g = rec.graph
        print(
            f"Graph        : {g.num_nodes} nodes | {g.num_edges} edges "
            f"(AST={g.ast_edges}, DFG={g.dfg_edges}, CFG={g.cfg_edges})"
        )
        trunc_tag = " [TRUNCATED >512]" if detector.last_truncated else " [FULL]"
        print(f"Tokens       : {detector.last_token_len}{trunc_tag}")

    if rec.detection is not None:
        d = rec.detection
        verdict = "VULNERABLE" if d.is_vulnerable else "SAFE"
        print(
            f"Scores       : p_bert={d.p_bert:.4f} | p_gnn={d.p_gnn:.4f} | "
            f"p_fused={d.p_fused:.4f} (threshold={d.threshold:.2f}) -> {verdict}"
        )

    if rec.localization is not None:
        loc = rec.localization
        print(f"Localization : {loc.method}")
        print(f"Flagged lines: {loc.flagged_lines}")
        print("\n--- Flagged Code Preview ---")
        for i, line in enumerate(loc.localized_code.splitlines(), start=1):
            marker = ">>" if i in loc.flagged_lines else "  "
            print(f"{marker} {i:>3}: {line}")

    if rec.patch is not None:
        print(f"\nPatch        : {rec.patch.status} ({rec.patch.strategy})")
    if rec.verification is not None:
        print(f"Verification : {rec.verification.status} [{rec.verification.verification_mode}]")

    print(f"Final status : {rec.final_status} | Latency: {rec.latency_ms:.1f} ms")
    audit_path = Path(args.out) / f"{target.stem or 'scan'}_audit.json"
    print(f"Audit JSON   : {audit_path}")
    if rec.extra.get("error"):
        print(f"Error detail : {rec.extra['error']}")

    print(
        "\nNote: Phase 1 prototype output (crossvul n=134; see `devarmor info` for baseline limits)."
    )
    return 1 if rec.final_status == "ERROR" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devarmor",
        description="DevArmor Phase 1 Python vulnerability detection & XAI pipeline CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show model config and holdout test metrics.")
    p_info.add_argument(
        "--artifacts",
        default="artifacts/devarmor_artifacts",
        help="Path to unpacked Kaggle artifact directory.",
    )
    p_info.set_defaults(func=cmd_info)

    p_scan = sub.add_parser("scan", help="Run the Phase 1 pipeline on a Python file.")
    p_scan.add_argument("file", help="Path to Python source file to scan.")
    p_scan.add_argument(
        "--artifacts",
        default="artifacts/devarmor_artifacts",
        help="Path to unpacked Kaggle artifact directory.",
    )
    p_scan.add_argument(
        "--out",
        default="artifacts/audit_records",
        help="Output directory for AuditRecord JSON files.",
    )
    p_scan.add_argument("--threshold", type=float, default=0.5, help="Fusion risk threshold.")
    p_scan.add_argument("--top-k", type=int, default=3, help="Number of lines to flag via XAI.")
    p_scan.add_argument(
        "--explainer-epochs",
        type=int,
        default=150,
        help="Optimization steps for GNNExplainer.",
    )
    p_scan.set_defaults(func=cmd_scan)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
