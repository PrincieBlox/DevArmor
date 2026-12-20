import argparse
import sys
from pathlib import Path

from devarmor.ci.github_adapter import GitHubPRAdapter
from devarmor.factory import create_pipeline
from devarmor.pipeline.chain import AuditContext
from devarmor.schemas import SourceArtifact


def _cmd_info(_args: argparse.Namespace) -> int:
    print("DevArmor Phase 2 Architecture (GoF Modular Pipeline)")
    print("Detectors : taint, bandit, codebert, rgcn, hybrid")
    print("Verifiers : none, rescan, docker")
    print("Prompts   : localized (<BUGS>/<BUGE>), unlocalized")
    print("Listeners : Console, JSONL, SARIF, Escalation")
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if not target.is_file():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 1

    code = target.read_text(encoding="utf-8")
    artifact = SourceArtifact(file_path=str(target), code=code)

    pipeline = create_pipeline(
        detector_name=args.detector,
        verifier_mode=args.verifier,
        artifacts_dir=args.artifacts_dir,
        poc_dir=args.poc_dir,
        enable_repair=args.repair,
        prompt_mode=args.prompt_mode,
        audit_path=args.audit_out,
        sarif_path=args.sarif_out,
    )

    ctx = pipeline.handle(AuditContext(artifact=artifact))

    if args.post_pr:
        adapter = GitHubPRAdapter()
        posted = adapter.post_review_comment(ctx.to_record())
        print(f"[DevArmor] GitHub PR comment posted: {posted}")

    if ctx.final_status.startswith("ESCALATED") or ctx.final_status == "DETECTED_NO_REPAIR":
        return 2 if args.fail_on_vuln else 0
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devarmor",
        description="AST-Guided Vulnerability Detection & Automated PR Remediation Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    info_p = sub.add_parser("info", help="Show Phase 2 architecture components.")
    info_p.set_defaults(func=_cmd_info)

    scan_p = sub.add_parser("scan", help="Scan a single Python file.")
    scan_p.add_argument("target", help="Path to the Python file to scan.")
    scan_p.add_argument(
        "--detector",
        default="hybrid",
        choices=["taint", "bandit", "codebert", "rgcn", "hybrid"],
        help="Detector strategy (default: hybrid).",
    )
    scan_p.add_argument(
        "--verifier",
        default="rescan",
        choices=["none", "rescan", "docker"],
        help="Patch verifier strategy (default: rescan).",
    )
    scan_p.add_argument(
        "--artifacts-dir",
        default="artifacts/devarmor_artifacts",
        help="Directory containing trained model artifacts.",
    )
    scan_p.add_argument(
        "--poc-dir",
        default=None,
        help="Directory with exploit.py and test_func.py (required for --verifier docker).",
    )
    scan_p.add_argument(
        "--repair",
        action="store_true",
        help="Enable LLM patch generation.",
    )
    scan_p.add_argument(
        "--prompt-mode",
        default="localized",
        choices=["localized", "unlocalized"],
        help="Repair prompt strategy (default: localized).",
    )
    scan_p.add_argument(
        "--audit-out",
        default="artifacts/audit_records/audit.jsonl",
        help="Path for JSONL audit log.",
    )
    scan_p.add_argument(
        "--sarif-out",
        default=None,
        help="Optional path for SARIF 2.1.0 output.",
    )
    scan_p.add_argument(
        "--post-pr",
        action="store_true",
        help="Post finding/suggestion as a GitHub PR comment.",
    )
    scan_p.add_argument(
        "--fail-on-vuln",
        action="store_true",
        help="Exit with code 2 if a vulnerability is detected/escalated.",
    )
    scan_p.set_defaults(func=_cmd_scan)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())