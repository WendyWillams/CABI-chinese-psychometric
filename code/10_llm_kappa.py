"""
Phase 4g: Quadratic-weighted Cohen's kappa — Qwen vs DeepSeek.

Reviewer request: report categorical agreement (not only rank/linear correlation)
between the two architecturally-independent LLM raters on the frozen 100-item
subset. Cohen's kappa requires discrete categories, so the 3-call means are
rounded back to the 1-5 integer scale before scoring.

Reads the cached per-item table produced by 09_llm_crossval.py. Makes NO API
calls.

Outputs:
  results/tables/table_llm_cross_validation_summary.csv  (kappa cols appended)
  results/tables/table_llm_kappa_confusion.csv           (5x5 confusion matrix)
  Console: kappa, confusion matrix, exact-agreement and >=2-point discrepancy counts.
"""

import sys
import functools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES = PROJECT_ROOT / "results" / "tables"

LABELS = [1, 2, 3, 4, 5]


def main():
    print("=" * 70)
    print("Phase 4g: Quadratic-weighted Cohen's kappa — Qwen vs DeepSeek")
    print("=" * 70)

    src = TABLES / "table_llm_cross_validation.csv"
    df = pd.read_csv(src, encoding="utf-8-sig")

    valid = df.dropna(subset=["qwen_raw", "deepseek_raw"])
    n_dropped = len(df) - len(valid)
    if n_dropped:
        print(f"Dropped {n_dropped} item(s) with missing scores")

    # Kappa needs discrete categories: round the 3-call means back to 1-5.
    qw = valid["qwen_raw"].round().astype(int).clip(1, 5)
    ds = valid["deepseek_raw"].round().astype(int).clip(1, 5)
    n = len(valid)
    print(f"Paired items: {n}  (3-call means rounded to 1-5 integer bands)\n")

    kappa_q = cohen_kappa_score(ds, qw, weights="quadratic", labels=LABELS)
    kappa_l = cohen_kappa_score(ds, qw, weights="linear", labels=LABELS)
    kappa_u = cohen_kappa_score(ds, qw, labels=LABELS)

    diff = (qw - ds).abs()
    n_exact = int((diff == 0).sum())
    n_within1 = int((diff <= 1).sum())
    n_ge2 = int((diff >= 2).sum())

    print("── Agreement ──")
    print(f"  Cohen's kappa (quadratic) = {kappa_q:.4f}")
    print(f"  Cohen's kappa (linear)    = {kappa_l:.4f}")
    print(f"  Cohen's kappa (unweighted)= {kappa_u:.4f}")

    print("\n── Discrepancy profile ──")
    print(f"  Exact agreement    : {n_exact}/{n}  ({n_exact / n:.1%})")
    print(f"  Within 1 point     : {n_within1}/{n}  ({n_within1 / n:.1%})")
    print(f"  Differ by >= 2     : {n_ge2}/{n}  ({n_ge2 / n:.1%})")

    # 5x5 confusion matrix (rows = DeepSeek, cols = Qwen)
    cm = confusion_matrix(ds, qw, labels=LABELS)
    cm_df = pd.DataFrame(cm,
                         index=[f"DS_{i}" for i in LABELS],
                         columns=[f"QW_{i}" for i in LABELS])

    print("\n── Confusion matrix (rows = DeepSeek, cols = Qwen) ──")
    print(cm_df.to_string())

    p_cm = TABLES / "table_llm_kappa_confusion.csv"
    cm_df.to_csv(p_cm, encoding="utf-8-sig")
    print(f"\nSaved confusion matrix : {p_cm}")

    # Append kappa columns to the existing summary row
    p_sum = TABLES / "table_llm_cross_validation_summary.csv"
    summary = pd.read_csv(p_sum, encoding="utf-8-sig")
    summary["kappa_quadratic"] = round(float(kappa_q), 4)
    summary["kappa_linear"] = round(float(kappa_l), 4)
    summary["kappa_unweighted"] = round(float(kappa_u), 4)
    summary["n_exact_agreement"] = n_exact
    summary["n_within_1"] = n_within1
    summary["n_diff_ge_2"] = n_ge2
    summary.to_csv(p_sum, index=False, encoding="utf-8-sig")
    print(f"Updated summary table  : {p_sum}")

    print("\n" + "=" * 70)
    print("DONE.")
    print("=" * 70)


if __name__ == "__main__":
    main()
