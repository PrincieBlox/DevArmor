import json
import warnings
from bisect import bisect_right
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.nn import RGCNConv, global_max_pool, global_mean_pool
from transformers import AutoModel, AutoTokenizer
from transformers import logging as hf_logging

from devarmor.schemas import DetectionResult, LocalizationResult, PatchResult, SourceArtifact

warnings.filterwarnings("ignore", message=".*torch-scatter.*")
hf_logging.set_verbosity_error()

REQUIRED_FILES = ("model_config.json", "rgcn_best.pt", "text_clf.pkl", "fusion_gate.pkl")


class RGCNDetector(nn.Module):
    """Typed AST+DFG Relational GCN matching train_kaggle.py exactly."""

    def __init__(self, in_dim: int = 768, hidden: int = 64, num_rel: int = 3, dropout: float = 0.4):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.conv1 = RGCNConv(hidden, hidden, num_relations=num_rel)
        self.conv2 = RGCNConv(hidden, hidden, num_relations=num_rel)
        self.head = nn.Linear(hidden * 2, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = self.drop(F.relu(self.proj(x)))
        h = self.drop(F.relu(self.conv1(h, edge_index, edge_type)))
        h = F.relu(self.conv2(h, edge_index, edge_type))
        g_mean = global_mean_pool(h, batch)
        g_max = global_max_pool(h, batch)
        return self.head(torch.cat([g_mean, g_max], dim=-1))


class DevArmorDetector:
    """CPU-only Phase 1 detector: frozen GraphCodeBERT + RGCN + Hybrid Fusion + GNNExplainer."""

    def __init__(
        self,
        artifacts_dir: str | Path = "artifacts/devarmor_artifacts",
        threshold: float = 0.5,
        top_k: int = 3,
        explainer_epochs: int = 150,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        missing = [fn for fn in REQUIRED_FILES if not (self.artifacts_dir / fn).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing artifacts in {self.artifacts_dir}: {', '.join(missing)}. "
                "Unpack devarmor_artifacts_v1.zip into artifacts/ first."
            )

        self.threshold = float(threshold)
        self.top_k = int(top_k)
        self.explainer_epochs = int(explainer_epochs)
        self.device = torch.device("cpu")

        self.config = json.loads((self.artifacts_dir / "model_config.json").read_text(encoding="utf-8"))
        self.encoder_name: str = self.config["encoder_name"]
        self.max_nodes: int = int(self.config.get("max_nodes", 1500))

        self.model = RGCNDetector(
            in_dim=int(self.config.get("in_dim", 768)),
            hidden=int(self.config["hidden_dim"]),
            num_rel=int(self.config["num_rel"]),
            dropout=float(self.config["dropout"]),
        ).to(self.device)
        state = torch.load(
            self.artifacts_dir / "rgcn_best.pt", map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state)
        self.model.eval()

        self.text_clf = joblib.load(self.artifacts_dir / "text_clf.pkl")
        self.fusion_gate = joblib.load(self.artifacts_dir / "fusion_gate.pkl")

        self.tokenizer = AutoTokenizer.from_pretrained(self.encoder_name)
        self.encoder = AutoModel.from_pretrained(self.encoder_name).to(self.device).eval()

        self.last_token_len: int = 0
        self.last_truncated: bool = False

    def _embed_code(self, code: str) -> tuple[torch.Tensor, np.ndarray, int, bool]:
        raw_token_len = len(self.tokenizer.encode(code, add_special_tokens=True, truncation=False))
        is_truncated = raw_token_len > 512

        enc = self.tokenizer(
            [code],
            return_offsets_mapping=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            hidden = self.encoder(**enc).last_hidden_state[0].cpu()
            attn = enc["attention_mask"][0].cpu()

        max_line = max(len(code.splitlines()), 1)
        line_starts = [0] + [i + 1 for i, ch in enumerate(code) if ch == "\n"]
        func_vec = hidden[attn.bool()].mean(dim=0)

        buckets: dict[int, list[torch.Tensor]] = {}
        for t, (s, e) in enumerate(offsets):
            if e > s and attn[t] == 1:
                ln = min(max(bisect_right(line_starts, s), 1), max_line)
                buckets.setdefault(ln, []).append(hidden[t])

        line_mat = torch.stack(
            [
                torch.stack(buckets[ln]).mean(dim=0) if ln in buckets else func_vec
                for ln in range(1, max_line + 1)
            ]
        ).float()
        return line_mat, func_vec.numpy().astype(np.float32), raw_token_len, is_truncated

    def detect(self, code: str, graph) -> DetectionResult:
        line_mat, func_vec, raw_len, is_trunc = self._embed_code(code)
        self.last_token_len = raw_len
        self.last_truncated = is_trunc

        graph.x = line_mat[graph.line_no - 1]
        p_bert = float(self.text_clf.predict_proba(func_vec.reshape(1, -1))[0, 1])

        self.model.eval()
        with torch.no_grad():
            logit = self.model(graph.x.float(), graph.edge_index, graph.edge_type).view(-1)[0]
            p_gnn = float(torch.sigmoid(logit).item())

        p_fused = float(
            self.fusion_gate.predict_proba(np.array([[p_bert, p_gnn]], dtype=np.float64))[0, 1]
        )

        return DetectionResult(
            model_name="RGCN+GraphCodeBERT+Fusion-v1",
            p_gnn=round(p_gnn, 6),
            is_vulnerable=bool(p_fused >= self.threshold),
            threshold=self.threshold,
            p_bert=round(p_bert, 6),
            p_fused=round(p_fused, 6),
        )

    def localize(self, code: str, graph, p_gnn: float) -> LocalizationResult:
        if getattr(graph, "x", None) is None:
            line_mat, _, _, _ = self._embed_code(code)
            graph.x = line_mat[graph.line_no - 1]

        torch.manual_seed(42)
        explainer = Explainer(
            model=self.model,
            algorithm=GNNExplainer(epochs=self.explainer_epochs),
            explanation_type="model",
            node_mask_type="object",
            edge_mask_type=None,
            model_config=dict(mode="binary_classification", task_level="graph", return_type="raw"),
        )
        explanation = explainer(
            graph.x.float().to(self.device),
            graph.edge_index.to(self.device),
            edge_type=graph.edge_type.to(self.device),
        )
        n_scores = explanation.node_mask.squeeze(-1).detach().cpu()

        line_scores: dict[int, float] = {}
        for ln, sc in zip(graph.line_no.tolist(), n_scores.tolist()):
            ln_i = int(ln)
            sc_f = float(sc)
            if ln_i not in line_scores or sc_f > line_scores[ln_i]:
                line_scores[ln_i] = sc_f

        top_pairs = sorted(line_scores.items(), key=lambda kv: kv[1], reverse=True)[: self.top_k]
        flagged_lines = sorted(ln for ln, _ in top_pairs)
        top_set = set(flagged_lines)

        localized = "\n".join(
            f"<BUGS> {line} <BUGE>" if i in top_set else line
            for i, line in enumerate(code.splitlines(), start=1)
        )
        return LocalizationResult(
            method=f"GNNExplainer(node_mask,epochs={self.explainer_epochs})",
            flagged_lines=flagged_lines,
            line_scores={ln: round(sc, 4) for ln, sc in sorted(line_scores.items())},
            localized_code=localized,
        )


def phase1_stub_patch(artifact: SourceArtifact, localization: LocalizationResult) -> PatchResult:
    """Phase 1 hook: LLM patch generation is deferred to Phase 2."""
    return PatchResult(
        status="SKIPPED_NO_API_KEY",
        strategy="phase2_llm_patch_pending",
        patched_code=None,
        unified_diff="",
        error=None,
    )
