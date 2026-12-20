import ast
import warnings
import torch
from torch_geometric.data import Data


class CodeGraphBuilder(ast.NodeVisitor):
    """Builds a typed AST + intraprocedural DFG graph.
    edge_type: 0 = AST_CHILD, 1 = AST_PARENT, 2 = DATA_FLOW
    """

    def __init__(self) -> None:
        self._node_ids: dict[int, int] = {}
        self.node_lines: list[int] = []
        self.node_kinds: list[str] = []
        self._stack: list[int] = []
        self._line_stack: list[int] = []
        self._edges: set[tuple[int, int, int]] = set()
        self.var_defs: dict[str, ast.AST] = {}

    def node_id(self, node: ast.AST, fallback_line: int = 1) -> int:
        key = id(node)
        if key not in self._node_ids:
            nid = len(self._node_ids)
            self._node_ids[key] = nid
            line = getattr(node, "lineno", None)
            self.node_lines.append(int(line) if line is not None else fallback_line)
            self.node_kinds.append(type(node).__name__)
        return self._node_ids[key]

    def _add_dfg(self, src: ast.AST, dst: ast.AST) -> None:
        cur_line = self._line_stack[-1] if self._line_stack else 1
        u = self.node_id(src, cur_line)
        v = self.node_id(dst, cur_line)
        if u != v:
            self._edges.add((u, v, 2))

    def visit(self, node: ast.AST):
        cur_line = getattr(node, "lineno", None)
        if cur_line is None:
            cur_line = self._line_stack[-1] if self._line_stack else 1
        nid = self.node_id(node, cur_line)
        if self._stack:
            parent = self._stack[-1]
            self._edges.add((parent, nid, 0))  # AST_CHILD
            self._edges.add((nid, parent, 1))  # AST_PARENT
        self._stack.append(nid)
        self._line_stack.append(cur_line)
        try:
            return super().visit(node)
        finally:
            self._stack.pop()
            self._line_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        old_defs = self.var_defs.copy()
        for dec in node.decorator_list:
            self.visit(dec)
        defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
        for d in defaults:
            self.visit(d)
        params = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        if node.args.vararg:
            params.append(node.args.vararg)
        if node.args.kwarg:
            params.append(node.args.kwarg)
        for arg in params:
            self.visit(arg)
            self.var_defs[arg.arg] = arg
        if node.returns:
            self.visit(node.returns)
        for stmt in node.body:
            self.visit(stmt)
        self.var_defs = old_defs

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)
            if isinstance(target, ast.Name):
                self._add_dfg(node.value, target)
                self.var_defs[target.id] = target

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
        self.visit(node.annotation)
        self.visit(node.target)
        if node.value is not None and isinstance(node.target, ast.Name):
            self._add_dfg(node.value, node.target)
            self.var_defs[node.target.id] = node.target

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        prev = self.var_defs.get(node.target.id) if isinstance(node.target, ast.Name) else None
        self.visit(node.target)
        if isinstance(node.target, ast.Name):
            if prev is not None:
                self._add_dfg(prev, node.target)
            self._add_dfg(node.value, node.target)
            self.var_defs[node.target.id] = node.target

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self.visit(node.target)
        if isinstance(node.target, ast.Name):
            self._add_dfg(node.iter, node.target)
            self.var_defs[node.target.id] = node.target
        for stmt in node.body + node.orelse:
            self.visit(stmt)

    visit_AsyncFor = visit_For

    def visit_withitem(self, node: ast.withitem) -> None:
        self.visit(node.context_expr)
        if node.optional_vars is not None:
            self.visit(node.optional_vars)
            if isinstance(node.optional_vars, ast.Name):
                self._add_dfg(node.context_expr, node.optional_vars)
                self.var_defs[node.optional_vars.id] = node.optional_vars

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id in self.var_defs:
            self._add_dfg(self.var_defs[node.id], node)
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self.generic_visit(node)
        for v in node.values:
            self._add_dfg(v, node)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        self.generic_visit(node)
        self._add_dfg(node.value, node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self.generic_visit(node)
        self._add_dfg(node.left, node)
        self._add_dfg(node.right, node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        self._add_dfg(node.value, node)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        self._add_dfg(node.func, node)
        for arg in node.args:
            self._add_dfg(arg, node)
        for kw in node.keywords:
            self._add_dfg(kw.value, node)


def parse_with_builder(code: str) -> CodeGraphBuilder | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None
    builder = CodeGraphBuilder()
    builder.visit(tree)
    return builder


def code_to_graph(code: str, label: int | None = None, max_nodes: int = 1500) -> Data | None:
    builder = parse_with_builder(code)
    if builder is None:
        return None
    num_nodes = len(builder.node_lines)
    if num_nodes == 0 or num_nodes > max_nodes or not builder._edges:
        return None

    max_line = max(len(code.splitlines()), 1)
    clamped_lines = [min(max(ln, 1), max_line) for ln in builder.node_lines]
    edges = sorted(builder._edges)

    data = Data(
        num_nodes=num_nodes,
        edge_index=torch.tensor(
            [[u for u, _, _ in edges], [v for _, v, _ in edges]], dtype=torch.long
        ),
        edge_type=torch.tensor([t for _, _, t in edges], dtype=torch.long),
        line_no=torch.tensor(clamped_lines, dtype=torch.long),
    )
    if label is not None:
        data.y = torch.tensor([label], dtype=torch.float32)
    return data


class AstToPyGAdapter:
    """Adapter translating Python source (via CodeGraphBuilder) into a PyG Data graph."""

    def __init__(self, max_nodes: int = 1500) -> None:
        self.max_nodes = max_nodes

    def adapt(self, code: str, label: int | None = None) -> Data | None:
        return code_to_graph(code, label=label, max_nodes=self.max_nodes)