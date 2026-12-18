import glob
import json
import os
import shutil
import warnings

warnings.filterwarnings('ignore', message='.*torch-scatter.*')
import subprocess
import sys
import tempfile
from bisect import bisect_right
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.explain.metric import unfaithfulness
from torch_geometric.loader import DataLoader
from torch_geometric.nn import RGCNConv, global_max_pool, global_mean_pool
from transformers import AutoModel, AutoTokenizer


def locate_file(filename: str, fallback_paths: list[str]) -> str:
    for p in fallback_paths:
        if Path(p).exists():
            return p
    hits = sorted(glob.glob(f"/kaggle/input/**/{filename}", recursive=True))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Could not find {filename}. Checked {fallback_paths} and /kaggle/input/**")


# Auto-locate graph_builder.py on Kaggle or locally
gb_path = locate_file("graph_builder.py", ["src/devarmor/graph_builder.py", "graph_builder.py"])
sys.path.insert(0, str(Path(gb_path).resolve().parent))
from graph_builder import code_to_graph, parse_with_builder  # noqa: E402

CSV_PATH = locate_file("dataset_labeled.csv", ["data/dataset_labeled.csv", "dataset_labeled.csv"])
OUT_DIR = "devarmor_artifacts"
ENCODER_NAME = "microsoft/graphcodebert-base"
MAX_NODES = 1500
HIDDEN_DIM = 64
DROPOUT = 0.4
EPOCHS = 40
BATCH_SIZE = 16
SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


class RGCNDetector(nn.Module):
    """Typed AST+DFG Relational GCN with mean+max readout (preserves localized bug spikes)."""

    def __init__(self, in_dim: int = 768, hidden: int = HIDDEN_DIM, num_rel: int = 3, dropout: float = DROPOUT):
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
        return self.head(torch.cat([g_mean, g_max], dim=-1))  # [B, 1]


def run_bandit_baseline(df: pd.DataFrame) -> np.ndarray:
    preds = []
    for code in df["code"]:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            tmp_path = f.name
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "bandit", "-f", "json", "-q", tmp_path],
                capture_output=True,
                text=True,
                timeout=15,
            )
            data = json.loads(proc.stdout) if proc.stdout.strip() else {}
            preds.append(1 if data.get("results") else 0)
        except Exception:
            preds.append(0)
        finally:
            os.remove(tmp_path)
    return np.array(preds)


def compute_embeddings(codes: list[str], tokenizer, encoder, batch_size: int = 32):
    """Returns (per_line_vectors [list of (L, 768) fp16], func_vectors [(N, 768) fp32])."""
    all_line_embs = []
    all_func_vecs = []
    for start in range(0, len(codes), batch_size):
        batch_codes = codes[start : start + batch_size]
        enc = tokenizer(
            batch_codes,
            return_offsets_mapping=True,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        offsets_batch = enc.pop("offset_mapping").tolist()
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            hidden = encoder(**enc).last_hidden_state.cpu()
            attn = enc["attention_mask"].cpu()

        for b, code in enumerate(batch_codes):
            max_line = max(len(code.splitlines()), 1)
            line_starts = [0] + [i + 1 for i, ch in enumerate(code) if ch == "\n"]
            func_vec = hidden[b][attn[b].bool()].mean(dim=0)
            all_func_vecs.append(func_vec.numpy())

            buckets: dict[int, list[torch.Tensor]] = {}
            for t, (s, e) in enumerate(offsets_batch[b]):
                if e > s and attn[b, t] == 1:
                    ln = min(max(bisect_right(line_starts, s), 1), max_line)
                    buckets.setdefault(ln, []).append(hidden[b, t])

            line_mat = torch.stack(
                [torch.stack(buckets[ln]).mean(dim=0) if ln in buckets else func_vec for ln in range(1, max_line + 1)]
            )
            all_line_embs.append(line_mat.to(torch.float16))
    return all_line_embs, np.stack(all_func_vecs).astype(np.float32)


def build_split_graphs(df: pd.DataFrame, tokenizer, encoder, split_name: str):
    raw_items = []
    skipped = 0
    for r in df.itertuples(index=False):
        g = code_to_graph(r.code, label=int(r.label), max_nodes=MAX_NODES)
        if g is None:
            skipped += 1
            continue
        raw_items.append((g, r.code, int(r.label), str(r.cwe_id)))
    print(f"[{split_name}] Built {len(raw_items)} graphs (skipped {skipped} >{MAX_NODES} nodes or empty)")

    line_embs, func_vecs = compute_embeddings([x[1] for x in raw_items], tokenizer, encoder)
    graphs, meta = [], []
    for (g, code, lbl, cwe), line_mat in zip(raw_items, line_embs):
        g.x = line_mat[g.line_no - 1]
        graphs.append(g)
        meta.append({"code": code, "label": lbl, "cwe_id": cwe})
    return graphs, func_vecs, meta


@torch.no_grad()
def evaluate_gnn(model, loader):
    model.eval()
    ys, probs, losses = [], [], []
    criterion = nn.BCEWithLogitsLoss()
    for batch in loader:
        batch = batch.to(DEVICE)
        logits = model(batch.x.float(), batch.edge_index, batch.edge_type, batch.batch).view(-1)
        loss = criterion(logits, batch.y.view(-1))
        losses.append(loss.item() * batch.num_graphs)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(batch.y.view(-1).cpu().numpy())
    y_true = np.concatenate(ys).astype(int)
    y_prob = np.concatenate(probs)
    y_pred = (y_prob >= 0.5).astype(int)
    return sum(losses) / len(y_true), y_true, y_prob, y_pred


def metric_row(name: str, y_true, y_pred, y_prob=None) -> dict:
    auc = round(float(roc_auc_score(y_true, y_prob)), 4) if (y_prob is not None and len(np.unique(y_true)) == 2) else None
    return {
        "model": name,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "roc_auc": auc,
    }


def save_subgraph_plot(code: str, top_lines: set[int], cwe_id: str, out_path: str) -> None:
    builder = parse_with_builder(code)
    if builder is None:
        return
    G = nx.DiGraph()
    for nid, (ln, kind) in enumerate(zip(builder.node_lines, builder.node_kinds)):
        G.add_node(nid, line=ln, kind=kind)
    for u, v, t in builder._edges:
        if t in (0, 2):  # Plot AST_CHILD and DATA_FLOW cleanly (omit reverse AST_PARENT clutter)
            G.add_edge(u, v, rel=t)

    flagged_nodes = {n for n, d in G.nodes(data=True) if d["line"] in top_lines}
    keep = set(flagged_nodes)
    for n in list(flagged_nodes):
        keep.update(G.predecessors(n))
        keep.update(G.successors(n))
    keep_list = sorted(keep)[:36]
    sub = G.subgraph(keep_list).copy()
    if sub.number_of_nodes() == 0:
        return

    pos = nx.spring_layout(sub, seed=SEED, k=0.9)
    node_colors = ["#d9534f" if n in flagged_nodes else "#5b9bd5" for n in sub.nodes()]
    labels = {n: f"{sub.nodes[n]['kind']}\n(L{sub.nodes[n]['line']})" for n in sub.nodes()}
    ast_edges = [(u, v) for u, v, d in sub.edges(data=True) if d["rel"] == 0]
    dfg_edges = [(u, v) for u, v, d in sub.edges(data=True) if d["rel"] == 2]

    plt.figure(figsize=(8.5, 6))
    nx.draw_networkx_edges(sub, pos, edgelist=ast_edges, edge_color="#888888", arrows=True, arrowsize=10, width=1.0, alpha=0.7)
    nx.draw_networkx_edges(sub, pos, edgelist=dfg_edges, edge_color="#c0392b", style="dashed", arrows=True, arrowsize=12, width=1.6, alpha=0.9)
    nx.draw_networkx_nodes(sub, pos, node_color=node_colors, node_size=650, edgecolors="white", linewidths=1.0)
    nx.draw_networkx_labels(sub, pos, labels=labels, font_size=6.5, font_color="white", font_weight="bold")
    plt.title(f"Explained AST+DFG Subgraph (CWE: {cwe_id} | Red = Flagged Lines, Dashed = DATA_FLOW)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    print(f"=== DevArmor Phase 1 Training ===")
    print(f"Device: {DEVICE} | torch: {torch.__version__} | CSV: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # 1. Load frozen GraphCodeBERT encoder
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    encoder = AutoModel.from_pretrained(ENCODER_NAME).to(DEVICE).eval()

    # 2. Extract graphs + cached line & function vectors
    train_graphs, X_tr_txt, train_meta = build_split_graphs(train_df, tokenizer, encoder, "train")
    val_graphs, X_va_txt, val_meta = build_split_graphs(val_df, tokenizer, encoder, "val")
    test_graphs, X_te_txt, test_meta = build_split_graphs(test_df, tokenizer, encoder, "test")

    y_tr = np.array([m["label"] for m in train_meta])
    y_va = np.array([m["label"] for m in val_meta])
    y_te = np.array([m["label"] for m in test_meta])

    # 3. Baseline 1: Bandit static AST rules
    test_code_df = pd.DataFrame(test_meta)
    bandit_pred = run_bandit_baseline(test_code_df)
    print("\n[Baseline 1] Bandit:", metric_row("Bandit", y_te, bandit_pred))

    # 4. Baseline 2: Frozen GraphCodeBERT + Logistic Regression (semantic-only)
    text_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, random_state=SEED))
    text_clf.fit(X_tr_txt, y_tr)
    joblib.dump(text_clf, f"{OUT_DIR}/text_clf.pkl")
    p_va_txt = text_clf.predict_proba(X_va_txt)[:, 1]
    p_te_txt = text_clf.predict_proba(X_te_txt)[:, 1]
    pred_te_txt = (p_te_txt >= 0.5).astype(int)
    print("[Baseline 2] GraphCodeBERT+LogReg:", metric_row("GraphCodeBERT+LogReg", y_te, pred_te_txt, p_te_txt))

    # 5. Core Model: RGCNConv (AST + DFG + frozen GraphCodeBERT line vectors)
    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_graphs, batch_size=BATCH_SIZE)

    model = RGCNDetector(in_dim=768, hidden=HIDDEN_DIM, num_rel=3, dropout=DROPOUT).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_f1": [], "val_mcc": [], "val_auc": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_n = 0.0, 0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            logits = model(batch.x.float(), batch.edge_index, batch.edge_type, batch.batch).view(-1)
            loss = criterion(logits, batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * batch.num_graphs
            total_n += batch.num_graphs

        tr_loss = total_loss / max(total_n, 1)
        val_loss, yv, pv, yv_pred = evaluate_gnn(model, val_loader)
        vf1 = f1_score(yv, yv_pred, zero_division=0)
        vmcc = matthews_corrcoef(yv, yv_pred)
        vauc = roc_auc_score(yv, pv)

        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(vf1)
        history["val_mcc"].append(vmcc)
        history["val_auc"].append(vauc)

        if vauc > best_auc:
            best_auc = vauc
            torch.save(model.state_dict(), f"{OUT_DIR}/rgcn_best.pt")

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:02d} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_F1={vf1:.4f} | val_AUC={vauc:.4f}")

    # Save architecture metadata so detector.py never mismatches dimensions
    with open(f"{OUT_DIR}/model_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "encoder_name": ENCODER_NAME,
                "in_dim": 768,
                "hidden_dim": HIDDEN_DIM,
                "num_rel": 3,
                "dropout": DROPOUT,
                "max_nodes": MAX_NODES,
                "best_val_auc": round(float(best_auc), 4),
            },
            f,
            indent=2,
        )

    # 6. Load best RGCN & fit Hybrid Fusion Gate strictly on VALIDATION set
    model.load_state_dict(torch.load(f"{OUT_DIR}/rgcn_best.pt", map_location=DEVICE, weights_only=True))
    _, _, p_va_gnn, _ = evaluate_gnn(model, val_loader)
    _, yt, p_te_gnn, pred_te_gnn = evaluate_gnn(model, test_loader)

    fusion_gate = LogisticRegression(random_state=SEED)
    fusion_gate.fit(np.column_stack([p_va_txt, p_va_gnn]), y_va)
    joblib.dump(fusion_gate, f"{OUT_DIR}/fusion_gate.pkl")
    p_te_fus = fusion_gate.predict_proba(np.column_stack([p_te_txt, p_te_gnn]))[:, 1]
    pred_te_fus = (p_te_fus >= 0.5).astype(int)

    metrics = pd.DataFrame([
        metric_row("Bandit (Static)", y_te, bandit_pred),
        metric_row("GraphCodeBERT+LogReg", y_te, pred_te_txt, p_te_txt),
        metric_row("RGCN (AST+DFG)", yt, pred_te_gnn, p_te_gnn),
        metric_row("Hybrid Fusion", yt, pred_te_fus, p_te_fus),
    ])
    metrics.to_csv(f"{OUT_DIR}/metrics_summary.csv", index=False)
    print("\n=== FINAL TEST METRICS (n=" + str(len(yt)) + ") ===")
    print(metrics.to_string(index=False))
    print(f"\nFusion Gate weights [text, gnn]: {fusion_gate.coef_.round(4).tolist()} | intercept: {fusion_gate.intercept_.round(4).tolist()}")

    pd.DataFrame(history).to_csv(f"{OUT_DIR}/history.csv", index=False)
    pd.DataFrame({
        "label": yt,
        "cwe_id": test_code_df["cwe_id"],
        "bandit_pred": bandit_pred,
        "text_prob": p_te_txt,
        "gnn_prob": p_te_gnn,
        "fusion_prob": p_te_fus,
        "gnn_pred": pred_te_gnn,
        "fusion_pred": pred_te_fus,
    }).to_csv(f"{OUT_DIR}/test_predictions.csv", index=False)

    # 7. Export 300-DPI Report Figures
    fig, ax1 = plt.subplots(figsize=(6.5, 4.2))
    ax1.plot(history["epoch"], history["train_loss"], label="Train Loss")
    ax1.plot(history["epoch"], history["val_loss"], label="Val Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("BCE Loss"); ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(history["epoch"], history["val_auc"], "g--", label="Val ROC-AUC")
    ax2.set_ylabel("Val ROC-AUC")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    plt.title("RGCNConv Training Dynamics (Pair-Grouped crossvul)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_loss_curve.png", dpi=300); plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    panels = [
        ("Bandit (Static)", bandit_pred),
        ("GraphCodeBERT+LogReg", pred_te_txt),
        ("RGCN (AST+DFG)", pred_te_gnn),
        ("Hybrid Fusion", pred_te_fus),
    ]
    for ax, (title, preds) in zip(axes.flat, panels):
        ConfusionMatrixDisplay(confusion_matrix(yt, preds), display_labels=["Safe", "Vuln"]).plot(ax=ax, colorbar=False)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_confusion_matrices.png", dpi=300); plt.close()

    plt.figure(figsize=(6, 4.8))
    for name, probs in [
        ("GraphCodeBERT+LogReg", p_te_txt),
        ("RGCN (AST+DFG)", p_te_gnn),
        ("Hybrid Fusion", p_te_fus),
    ]:
        fpr, tpr, _ = roc_curve(yt, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(yt, probs):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Test Split (n=" + str(len(yt)) + ")")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_roc_curves.png", dpi=300); plt.close()

    cols = ["precision", "recall", "f1", "mcc"]
    x_pos = np.arange(len(cols))
    w = 0.2
    plt.figure(figsize=(8.2, 4.4))
    for i, row_name in enumerate(metrics["model"]):
        vals = [metrics.loc[i, c] for c in cols]
        plt.bar(x_pos + (i - 1.5) * w, vals, w, label=row_name)
    plt.xticks(x_pos, ["Precision", "Recall", "F1", "MCC"])
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylim(-0.3, 1.05); plt.title("Test Split Comparison (Phase 1 Prototype)")
    plt.legend(fontsize=8); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_comparison_bar.png", dpi=300); plt.close()

    # 8. GNNExplainer localization + AST/DFG subgraph visual
    tp_idxs = np.where((yt == 1) & (pred_te_gnn == 1))[0]
    if len(tp_idxs) == 0:
        tp_idxs = np.where(yt == 1)[0]
    idx = int(tp_idxs[np.argmax(p_te_gnn[tp_idxs])])
    g = test_graphs[idx]
    code = test_meta[idx]["code"]
    cwe_id = test_meta[idx]["cwe_id"]

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=150),
        explanation_type="model",
        node_mask_type="object",
        edge_mask_type=None,  # FIX: avoids RGCNConv per-relation edge_mask AssertionError
        model_config=dict(mode="binary_classification", task_level="graph", return_type="raw"),
    )
    explanation = explainer(g.x.float().to(DEVICE), g.edge_index.to(DEVICE), edge_type=g.edge_type.to(DEVICE))
    n_scores = explanation.node_mask.squeeze(-1).detach().cpu()
    print(f"\n[GNNExplainer sanity] CWE={cwe_id} | prob={p_te_gnn[idx]:.4f} | node_std={n_scores.std().item():.4f} | min={n_scores.min().item():.4f} | max={n_scores.max().item():.4f}")
    try:
        uf = unfaithfulness(explainer, explanation)
        print(f"[GNNExplainer sanity] unfaithfulness={float(uf):.4f}")
    except Exception as exc:
        print(f"[GNNExplainer sanity] unfaithfulness skipped: {exc}")

    line_scores: dict[int, float] = {}
    for ln, sc in zip(g.line_no.tolist(), n_scores.tolist()):
        line_scores[ln] = max(line_scores.get(ln, 0.0), sc)
    top_lines = {ln for ln, _ in sorted(line_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]}

    localized = [f"<BUGS> {line} <BUGE>" if i in top_lines else line for i, line in enumerate(code.splitlines(), start=1)]
    with open(f"{OUT_DIR}/sample_localized.txt", "w", encoding="utf-8") as f:
        f.write(f"CWE: {cwe_id} | RGCN Prob: {p_te_gnn[idx]:.4f} | Flagged lines: {sorted(top_lines)}\n\n")
        f.write("\n".join(localized))

    top_plot = sorted(line_scores.items(), key=lambda kv: kv[1], reverse=True)[:10]
    plt.figure(figsize=(6.8, 4))
    plt.barh([f"Line {ln}" for ln, _ in reversed(top_plot)], [sc for _, sc in reversed(top_plot)], color="#d9534f")
    plt.xlabel("GNNExplainer Node Importance (max per line)")
    plt.title(f"Line-Level XAI Attribution (Sample: {cwe_id})")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig_gnn_explainer.png", dpi=300); plt.close()

    save_subgraph_plot(code, top_lines, cwe_id, f"{OUT_DIR}/fig_ast_dfg_subgraph.png")
    print(f"\nAll artifacts saved to {OUT_DIR}/:")
    for fn in sorted(os.listdir(OUT_DIR)):
        print("  -", fn)
    if len(test_df) == len(yt) and (test_df["label"].values == yt).all():
        print("\n=== PAIRED ACCURACY (vuln > fixed) ===")
        for col_name, vals in [("text_prob", p_te_txt), ("gnn_prob", p_te_gnn), ("fusion_prob", p_te_fus)]:
            piv = pd.DataFrame({"pair_id": test_df["pair_id"].values, "label": yt, "p": vals}).pivot(index="pair_id", columns="label", values="p").dropna()
            wins = int((piv[1] > piv[0]).sum())
            ties = int((piv[1] == piv[0]).sum())
            print(f"  {col_name:<12}: {wins}/{len(piv)} = {wins/len(piv):.4f} (ties={ties})")
    zip_base = "devarmor_artifacts_v1"
    zip_file = shutil.make_archive(zip_base, "zip", ".", OUT_DIR)
    print(f"\nCreated archive: {zip_file}")


if __name__ == "__main__":
    main()