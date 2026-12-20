import ast
import warnings
from typing import Any

import numpy as np

from devarmor.adapters.bandit import BanditAdapter
from devarmor.schemas import DetectionResult, LocalizationResult

SANITIZERS = {"quote", "basename", "escape", "int", "float", "bool"}
TAINT_SOURCE_CALLS = {"input", "getenv"}
TAINT_SOURCE_ATTRS = {"args", "form", "json", "values", "params", "query", "argv", "GET", "POST"}


class _TaintVisitor(ast.NodeVisitor):
    """Lightweight intraprocedural source-to-sink AST taint tracer."""

    def __init__(self) -> None:
        self.tainted: set[str] = set()
        self.hits: list[tuple[int, str]] = []

    def _is_tainted(self, node: ast.AST | None) -> bool:
        if node is None:
            return False
        if isinstance(node, ast.Name):
            return node.id in self.tainted
        if isinstance(node, ast.Subscript):
            return self._is_tainted(node.value) or self._is_tainted(node.slice)
        if isinstance(node, ast.Attribute):
            if node.attr in TAINT_SOURCE_ATTRS:
                return True
            return self._is_tainted(node.value)
        if isinstance(node, ast.BinOp):
            return self._is_tainted(node.left) or self._is_tainted(node.right)
        if isinstance(node, ast.JoinedStr):
            return any(self._is_tainted(v) for v in node.values)
        if isinstance(node, ast.FormattedValue):
            return self._is_tainted(node.value)
        if isinstance(node, ast.Call):
            fn_name = self._call_name(node.func)
            short = fn_name.rsplit(".", 1)[-1]
            if short in SANITIZERS:
                return False
            if short in TAINT_SOURCE_CALLS:
                return True
            return any(self._is_tainted(a) for a in node.args) or any(
                self._is_tainted(k.value) for k in node.keywords
            )
        return False

    @staticmethod
    def _call_name(func: ast.AST) -> str:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            base = _TaintVisitor._call_name(func.value)
            return f"{base}.{func.attr}" if base else func.attr
        return ""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        saved = self.tainted.copy()
        params = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        for arg in params:
            if arg.arg not in {"self", "cls"}:
                self.tainted.add(arg.arg)
        for stmt in node.body:
            self.visit(stmt)
        self.tainted = saved

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node: ast.Assign) -> None:
        val_tainted = self._is_tainted(node.value)
        self.visit(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if val_tainted:
                    self.tainted.add(target.id)
                else:
                    self.tainted.discard(target.id)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            val_tainted = self._is_tainted(node.value)
            self.visit(node.value)
            if isinstance(node.target, ast.Name):
                if val_tainted:
                    self.tainted.add(node.target.id)
                else:
                    self.tainted.discard(node.target.id)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name) and self._is_tainted(node.value):
            self.tainted.add(node.target.id)
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        name = self._call_name(node.func)
        short = name.rsplit(".", 1)[-1]
        args_tainted = any(self._is_tainted(a) for a in node.args)
        lineno = int(getattr(node, "lineno", 1))

        if name in {"os.system", "os.popen"} and args_tainted:
            self.hits.append((lineno, "CWE-78"))
        elif name.startswith("subprocess.") and short in {"run", "Popen", "call", "check_output", "check_call"}:
            shell_true = any(
                k.arg == "shell" and isinstance(k.value, ast.Constant) and k.value.value is True
                for k in node.keywords
            )
            if shell_true and args_tainted:
                self.hits.append((lineno, "CWE-78"))
        elif short in {"execute", "executemany"} and node.args and self._is_tainted(node.args[0]):
            self.hits.append((lineno, "CWE-89"))
        elif name in {"eval", "exec", "compile"} and args_tainted:
            self.hits.append((lineno, "CWE-94"))
        elif name in {"pickle.loads", "pickle.load", "marshal.loads"} and args_tainted:
            self.hits.append((lineno, "CWE-502"))
        elif name == "yaml.load":
            has_safe = any(
                k.arg == "Loader" and "Safe" in self._call_name(k.value) for k in node.keywords
            )
            if args_tainted and not has_safe:
                self.hits.append((lineno, "CWE-502"))
        elif name == "open" and node.args and self._is_tainted(node.args[0]):
            self.hits.append((lineno, "CWE-22"))

        self.generic_visit(node)


class AstTaintStrategy:
    """Deterministic AST+DFG taint baseline (zero ML dependencies)."""

    name = "ast_taint"

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def analyze(self, code: str) -> list[tuple[int, str]]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
        except (SyntaxError, ValueError, TypeError, RecursionError):
            return []
        visitor = _TaintVisitor()
        visitor.visit(tree)
        return sorted(set(visitor.hits))

    def detect(self, code: str, graph: Any | None = None) -> DetectionResult:
        hits = self.analyze(code)
        score = 1.0 if hits else 0.0
        return DetectionResult(
            model_name="AST-Taint-Deterministic",
            p_gnn=score,
            p_bert=None,
            p_fused=score,
            is_vulnerable=bool(score >= self.threshold),
            threshold=self.threshold,
        )


class BanditStrategy:
    """Strategy wrapping BanditAdapter."""

    name = "bandit"

    def __init__(self, adapter: BanditAdapter | None = None, threshold: float = 0.5) -> None:
        self.adapter = adapter or BanditAdapter()
        self.threshold = threshold

    def detect(self, code: str, graph: Any | None = None) -> DetectionResult:
        return self.adapter.to_finding(self.adapter.scan(code), threshold=self.threshold)


class GNNExplainerWrapper:
    """Thin XAI wrapper delegating to DevArmorDetector.localize (edge_mask_type=None)."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend

    def localize(self, code: str, graph: Any, p_gnn: float) -> LocalizationResult:
        return self._backend.localize(code, graph, p_gnn)


class HybridFacade:
    """Facade exposing BERT-only, RGCN-only, fused detection, and GNNExplainer localization."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        self.explainer = GNNExplainerWrapper(backend)
        self.max_nodes: int = int(getattr(backend, "max_nodes", 1500))
        self.threshold: float = float(getattr(backend, "threshold", 0.5))

    def score_all(self, code: str, graph: Any) -> tuple[float, float, float]:
        import torch

        line_mat, func_vec, raw_len, is_trunc = self._backend._embed_code(code)
        self._backend.last_token_len = raw_len
        self._backend.last_truncated = is_trunc
        graph.x = line_mat[graph.line_no - 1]

        p_bert = float(self._backend.text_clf.predict_proba(func_vec.reshape(1, -1))[0, 1])
        self._backend.model.eval()
        with torch.no_grad():
            logit = self._backend.model(graph.x.float(), graph.edge_index, graph.edge_type).view(-1)[0]
            p_gnn = float(torch.sigmoid(logit).item())

        p_fused = float(
            self._backend.fusion_gate.predict_proba(np.array([[p_bert, p_gnn]], dtype=np.float64))[0, 1]
        )
        return p_bert, p_gnn, p_fused

    def detect(self, code: str, graph: Any) -> DetectionResult:
        return self._backend.detect(code, graph)

    def localize(self, code: str, graph: Any, p_gnn: float) -> LocalizationResult:
        return self.explainer.localize(code, graph, p_gnn)

    def predict_and_localize(self, code: str, graph: Any) -> tuple[DetectionResult, LocalizationResult | None]:
        det = self.detect(code, graph)
        loc = self.localize(code, graph, det.p_gnn) if det.is_vulnerable else None
        return det, loc


class CodeBertStrategy:
    name = "codebert"

    def __init__(self, facade: HybridFacade) -> None:
        self.facade = facade

    def detect(self, code: str, graph: Any) -> DetectionResult:
        p_bert, p_gnn, _ = self.facade.score_all(code, graph)
        return DetectionResult(
            model_name="GraphCodeBERT+LogReg",
            p_bert=round(p_bert, 6),
            p_gnn=round(p_gnn, 6),
            p_fused=round(p_bert, 6),
            is_vulnerable=bool(p_bert >= self.facade.threshold),
            threshold=self.facade.threshold,
        )


class RgcnStrategy:
    name = "rgcn"

    def __init__(self, facade: HybridFacade) -> None:
        self.facade = facade

    def detect(self, code: str, graph: Any) -> DetectionResult:
        p_bert, p_gnn, _ = self.facade.score_all(code, graph)
        return DetectionResult(
            model_name="RGCN-AST-DFG",
            p_bert=round(p_bert, 6),
            p_gnn=round(p_gnn, 6),
            p_fused=round(p_gnn, 6),
            is_vulnerable=bool(p_gnn >= self.facade.threshold),
            threshold=self.facade.threshold,
        )


class HybridStrategy:
    name = "hybrid"

    def __init__(self, facade: HybridFacade) -> None:
        self.facade = facade

    def detect(self, code: str, graph: Any) -> DetectionResult:
        return self.facade.detect(code, graph)