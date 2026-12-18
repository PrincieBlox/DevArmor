cat <<'EOF' > README.md
# DevArmor (Phase 1 Prototype)

AST + DFG + GraphCodeBERT vulnerability detection, GNNExplainer line localization, and audit-record CLI for Python functions.

## Quickstart (CPU-Only)

```bash
uv sync
devarmor info
devarmor scan artifacts/demo_load_module.py