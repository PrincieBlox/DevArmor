import ast
import sys
import textwrap
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_tree(code: object) -> ast.Module | None:
    if not isinstance(code, str) or not code.strip():
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(code)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def collect_functions(tree: ast.Module, source: str) -> dict[str, tuple[str, str, int] | None]:
    """Extract top-level functions and class methods by qualified name.
    Returns {qualname: (dedented_source, ast_dump_no_attrs, ast_node_count)} or None if ambiguous.
    """
    lines = source.splitlines()
    funcs: dict[str, tuple[str, str, int] | None] = {}

    def walk_scope(stmts: list[ast.stmt], prefix: str = "") -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{node.name}"
                if qual in funcs:
                    funcs[qual] = None  # Ambiguous overload/redefinition -> skip
                    continue
                dec_lines = [getattr(d, "lineno", node.lineno) for d in node.decorator_list]
                start = min(dec_lines + [node.lineno])
                end = getattr(node, "end_lineno", None)
                if end is None or start < 1 or end > len(lines):
                    continue
                dedented = textwrap.dedent("\n".join(lines[start - 1 : end])).strip("\n")
                sub_tree = parse_tree(dedented)
                if sub_tree is None:
                    continue
                n_nodes = sum(1 for _ in ast.walk(sub_tree))
                dump = ast.dump(node, include_attributes=False)
                funcs[qual] = (dedented, dump, n_nodes)
            elif isinstance(node, ast.ClassDef):
                walk_scope(node.body, f"{prefix}{node.name}.")

    walk_scope(tree.body)
    return funcs


def main(csv_path: str) -> None:
    raw_path = Path(csv_path)
    df = pd.read_csv(raw_path)
    df["source"] = df["source"].fillna("unknown").astype(str).str.strip()
    df["cwe_id"] = df["cwe_id"].fillna("UNKNOWN").astype(str).str.strip()

    # Keep ONLY intact multiline crossvul files (non-crossvul rows are flattened single-line text)
    cv = df[df["source"] == "crossvul"].dropna(subset=["vulnerable_code", "fixed_code"]).copy()
    print("=== DevArmor AST Function-Pair Extractor (crossvul) ===")
    print(f"Input file             : {raw_path.name}")
    print(f"crossvul file pairs    : {len(cv)}")

    valid_files = 0
    files_with_func_diff = 0
    files_no_func_diff = 0
    extracted = []

    for fpid, r in enumerate(cv.itertuples(index=False)):
        v_code = str(r.vulnerable_code)
        f_code = str(r.fixed_code)
        v_tree = parse_tree(v_code)
        f_tree = parse_tree(f_code)
        if v_tree is None or f_tree is None:
            continue
        valid_files += 1

        v_funcs = collect_functions(v_tree, v_code)
        f_funcs = collect_functions(f_tree, f_code)
        common = sorted(
            k for k in (v_funcs.keys() & f_funcs.keys())
            if v_funcs[k] is not None and f_funcs[k] is not None
        )

        changed_here = 0
        for qual in common:
            v_src, v_dump, v_nodes = v_funcs[qual]
            f_src, f_dump, f_nodes = f_funcs[qual]
            if v_dump != f_dump and v_src.strip() != f_src.strip():
                extracted.append({
                    "file_pair_id": fpid,
                    "func_name": qual,
                    "cwe_id": r.cwe_id,
                    "source": "crossvul",
                    "v_code": v_src,
                    "f_code": f_src,
                    "v_nodes": v_nodes,
                    "f_nodes": f_nodes,
                })
                changed_here += 1

        if changed_here > 0:
            files_with_func_diff += 1
        else:
            files_no_func_diff += 1

    print(f"Valid AST file pairs   : {valid_files}")
    print(f"Files with >=1 fn diff : {files_with_func_diff}")
    print(f"Files w/o matched diff : {files_no_func_diff} (module-level or renamed/added funcs)")
    print(f"Raw changed fn pairs   : {len(extracted)}")

    if not extracted:
        print("ERROR: No changed function pairs extracted.")
        sys.exit(1)

    pdf = pd.DataFrame(extracted)
    pdf["v_norm"] = pdf["v_code"].str.strip()
    pdf["f_norm"] = pdf["f_code"].str.strip()

    # 1. Deduplicate identical (vuln_fn, fixed_fn) pairs
    before = len(pdf)
    pdf = pdf.drop_duplicates(subset=["v_norm", "f_norm"]).reset_index(drop=True)
    pdf["pair_id"] = pdf.index
    print(f"Dropped dup fn pairs   : {before - len(pdf)}")

    # 2. Drop whole pair if either side appears with conflicting labels across dataset
    vuln_set = set(pdf["v_norm"])
    fixed_set = set(pdf["f_norm"])
    conflicting = vuln_set & fixed_set
    c_mask = pdf["v_norm"].isin(conflicting) | pdf["f_norm"].isin(conflicting)
    dropped_conflict = int(c_mask.sum())
    pdf = pdf[~c_mask].copy().reset_index(drop=True)
    print(f"Dropped conflict pairs : {dropped_conflict}")

    # 3. Group-split BY file_pair_id (70 / 15 / 15) so same-commit functions never leak
    fp_df = pdf.groupby("file_pair_id", as_index=False)["cwe_id"].first()
    cwe_counts = fp_df["cwe_id"].value_counts()
    fp_df["strat_key"] = fp_df["cwe_id"].where(fp_df["cwe_id"].map(cwe_counts) >= 10, "OTHER")
    sk_counts = fp_df["strat_key"].value_counts()
    strat_1 = fp_df["strat_key"] if (len(sk_counts) >= 2 and sk_counts.min() >= 2) else None

    train_fp, temp_fp = train_test_split(fp_df, test_size=0.30, random_state=42, stratify=strat_1)
    tk_counts = temp_fp["strat_key"].value_counts()
    strat_2 = temp_fp["strat_key"] if (len(tk_counts) >= 2 and tk_counts.min() >= 2) else None
    val_fp, test_fp = train_test_split(temp_fp, test_size=0.50, random_state=42, stratify=strat_2)

    split_map = {}
    for sname, sdf in [("train", train_fp), ("val", val_fp), ("test", test_fp)]:
        for fid in sdf["file_pair_id"]:
            split_map[fid] = sname
    pdf["split"] = pdf["file_pair_id"].map(split_map)

    # 4. Drop whole pair from val/test if either half leaks exact code from earlier split
    tr_codes = set(pdf.loc[pdf["split"] == "train", "v_norm"]) | set(pdf.loc[pdf["split"] == "train", "f_norm"])
    tv_leak = pdf["split"].isin(["val", "test"]) & (pdf["v_norm"].isin(tr_codes) | pdf["f_norm"].isin(tr_codes))
    dropped_tv = int(tv_leak.sum())
    pdf = pdf[~tv_leak].copy()

    va_codes = set(pdf.loc[pdf["split"] == "val", "v_norm"]) | set(pdf.loc[pdf["split"] == "val", "f_norm"])
    vt_leak = (pdf["split"] == "test") & (pdf["v_norm"].isin(va_codes) | pdf["f_norm"].isin(va_codes))
    dropped_vt = int(vt_leak.sum())
    pdf = pdf[~vt_leak].copy()
    print(f"Dropped leak pairs t->vt: {dropped_tv} | v->t: {dropped_vt}")

    # 5. Unpack balanced pairs into dataset_labeled.csv
    rows = []
    for r in pdf.itertuples(index=False):
        rows.append({
            "pair_id": int(r.pair_id), "file_pair_id": int(r.file_pair_id),
            "func_name": r.func_name, "split": r.split, "label": 1,
            "cwe_id": r.cwe_id, "source": r.source,
            "ast_nodes": int(r.v_nodes), "char_len": len(r.v_code),
            "code": r.v_code,
        })
        rows.append({
            "pair_id": int(r.pair_id), "file_pair_id": int(r.file_pair_id),
            "func_name": r.func_name, "split": r.split, "label": 0,
            "cwe_id": r.cwe_id, "source": r.source,
            "ast_nodes": int(r.f_nodes), "char_len": len(r.f_code),
            "code": r.f_code,
        })

    out = pd.DataFrame(rows)
    out_path = Path("data/dataset_labeled.csv")
    out.to_csv(out_path, index=False)

    print(f"\nSaved {out_path} ({len(out)} rows, {out['pair_id'].nunique()} balanced pairs)")
    print("\nSplit x Label counts (0=fixed/safe, 1=vulnerable):")
    print(pd.crosstab(out["split"], out["label"]).to_string())

    print("\nTop 15 CWEs (balanced rows):")
    print(out["cwe_id"].value_counts().head(15).to_string())

    cwes = out["cwe_id"].value_counts()
    print("\nClassic demo CWE row counts:")
    for c in ["CWE-89", "CWE-78", "CWE-22", "CWE-94", "CWE-502", "CWE-79", "CWE-918"]:
        print(f"  {c:<8}: {int(cwes.get(c, 0))}")

    print("\nModel sizing checks:")
    print(f"  Median AST nodes      : {int(out['ast_nodes'].median())}")
    print(f"  90th pct AST nodes    : {int(out['ast_nodes'].quantile(0.90))}")
    print(f"  Rows <= 800 AST nodes : {int((out['ast_nodes'] <= 800).sum())} ({(out['ast_nodes'] <= 800).mean()*100:.1f}%)")
    print(f"  Rows <= 1500 AST nodes: {int((out['ast_nodes'] <= 1500).sum())} ({(out['ast_nodes'] <= 1500).mean()*100:.1f}%)")
    print(f"  Median chars          : {int(out['char_len'].median())}")
    print(f"  90th pct chars        : {int(out['char_len'].quantile(0.90))}")
    print(f"  Rows <= 2000 chars    : {int((out['char_len'] <= 2000).sum())} ({(out['char_len'] <= 2000).mean()*100:.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: uv run python data_prep.py <path_to_csv>")
        sys.exit(1)
    main(sys.argv[1])
