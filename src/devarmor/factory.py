from pathlib import Path

from devarmor.detectors.base import DetectorStrategy
from devarmor.detectors.strategies import (
    AstTaintStrategy,
    BanditStrategy,
    CodeBertStrategy,
    HybridFacade,
    HybridStrategy,
    RgcnStrategy,
)
from devarmor.graph_builder import AstToPyGAdapter
from devarmor.pipeline.chain import PipelineHandler, build_default_pipeline
from devarmor.repair.llm import LlmClientAdapter
from devarmor.repair.prompts import BugsBugePrompt, UnlocalizedPrompt
from devarmor.reporting.listeners import (
    AuditListener,
    ConsoleListener,
    JsonlAuditListener,
    SarifListener,
    UnresolvedEscalationListener,
)
from devarmor.verify.base import BaseVerifier
from devarmor.verify.docker import DockerPocVerifier
from devarmor.verify.rescan import RescanVerifier

ML_DETECTORS = {"hybrid", "rgcn", "codebert"}


def _load_hybrid_facade(artifacts_dir: str | Path) -> HybridFacade:
    from devarmor.detector import DevArmorDetector

    return HybridFacade(DevArmorDetector(artifacts_dir=str(artifacts_dir)))


def build_detector(
    name: str,
    artifacts_dir: str | Path = "artifacts/devarmor_artifacts",
    facade: HybridFacade | None = None,
) -> tuple[DetectorStrategy, HybridFacade | None]:
    key = name.lower()
    if key == "taint":
        return AstTaintStrategy(), None
    if key == "bandit":
        return BanditStrategy(), None
    if key in ML_DETECTORS:
        fac = facade or _load_hybrid_facade(artifacts_dir)
        if key == "codebert":
            return CodeBertStrategy(fac), fac
        if key == "rgcn":
            return RgcnStrategy(fac), fac
        return HybridStrategy(fac), fac
    raise ValueError(f"Unknown detector '{name}'. Choose from: taint, bandit, codebert, rgcn, hybrid.")


def build_verifier(
    mode: str,
    detector: DetectorStrategy,
    poc_dir: str | Path | None = None,
) -> BaseVerifier | None:
    key = mode.lower()
    if key == "none":
        return None
    if key == "rescan":
        adapter = AstToPyGAdapter()
        return RescanVerifier(build_graph_fn=adapter.adapt, detect_fn=detector.detect)
    if key == "docker":
        if not poc_dir:
            raise ValueError("--poc-dir is required when --verifier docker is used.")
        return DockerPocVerifier(poc_dir=poc_dir)
    raise ValueError(f"Unknown verifier '{mode}'. Choose from: none, rescan, docker.")


def build_listeners(
    audit_path: str | Path | None = None,
    sarif_path: str | Path | None = None,
    escalation_path: str | Path | None = None,
) -> list[AuditListener]:
    listeners: list[AuditListener] = [ConsoleListener()]
    if audit_path:
        listeners.append(JsonlAuditListener(audit_path))
    if sarif_path:
        listeners.append(SarifListener(sarif_path))
    if escalation_path:
        listeners.append(UnresolvedEscalationListener(escalation_path))
    return listeners


def create_pipeline(
    detector_name: str = "hybrid",
    verifier_mode: str = "rescan",
    artifacts_dir: str | Path = "artifacts/devarmor_artifacts",
    poc_dir: str | Path | None = None,
    enable_repair: bool = False,
    prompt_mode: str = "localized",
    audit_path: str | Path | None = "artifacts/audit_records/audit.jsonl",
    sarif_path: str | Path | None = None,
    escalation_path: str | Path | None = "artifacts/audit_records/escalations.jsonl",
) -> PipelineHandler:
    detector, facade = build_detector(detector_name, artifacts_dir=artifacts_dir)
    require_graph = detector_name.lower() in ML_DETECTORS

    repairer = None
    if enable_repair:
        strategy = BugsBugePrompt() if prompt_mode == "localized" else UnlocalizedPrompt()
        repairer = LlmClientAdapter(prompt_strategy=strategy)

    verifier = build_verifier(verifier_mode, detector=detector, poc_dir=poc_dir)
    listeners = build_listeners(
        audit_path=audit_path,
        sarif_path=sarif_path,
        escalation_path=escalation_path,
    )
    return build_default_pipeline(
        detector=detector,
        localizer=facade,
        repairer=repairer,
        verifier=verifier,
        listeners=listeners,
        require_graph=require_graph,
    )