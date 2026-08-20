"""
Revision task 0: character-counting convention — reconciliation and robustness.

The submitted manuscript's Table 1 reports mean characters computed as the raw
string length (full-width punctuation and digits included). The code counts
CJK ideographs only. This script:

  0.1 Rebuilds Table 1 with BOTH conventions side by side (mean/min/max),
      labelling reading time as derived from the Chinese-character count.
  0.2 Recomputes the full per-item CABI under both conventions and reports
      the rank agreement (Spearman rho) as a formal robustness analysis.
  0.4 Verifies that the reading-speed constant (0.20 / 0.30 / 0.40 s per
      character) cannot affect CABI, because reading_time is min-max
      normalised before entering the index. Answers R4 point 8.

Outputs:
  results/tables/revision/table1_charcount_dual.csv
  results/tables/revision/table_charcount_convention_robustness.csv
  results/tables/revision/table_reading_speed_invariance.csv
"""

import sys
import functools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.revision_common import (
    SCALE_ORDER, REV_TABLES, READING_SPEED_SEC_PER_CHAR,
    build_item_level, build_scale_level, compute_cabi,
)

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)


def task_0_1(item_df):
    print("=" * 74)
    print("0.1  Table 1 with BOTH character-counting conventions")
    print("=" * 74)

    g = item_df.groupby("scale")
    t = pd.DataFrame({
        "n_items": g.size(),
        "mean_chars_all": g["char_all"].mean(),
        "min_chars_all": g["char_all"].min(),
        "max_chars_all": g["char_all"].max(),
        "mean_chars_chinese": g["char_cjk"].mean(),
        "min_chars_chinese": g["char_cjk"].min(),
        "max_chars_chinese": g["char_cjk"].max(),
    }).loc[SCALE_ORDER]

    # Reading time is defined on the Chinese-character count (see 0.3/0.4 note)
    t["mean_reading_time_sec_from_chinese"] = READING_SPEED_SEC_PER_CHAR * t["mean_chars_chinese"]
    t["total_reading_time_min_from_chinese"] = (
        READING_SPEED_SEC_PER_CHAR * g["char_cjk"].sum().loc[SCALE_ORDER] / 60.0)
    t["punct_digit_gap_per_item"] = t["mean_chars_all"] - t["mean_chars_chinese"]
    t["ratio_all_to_chinese"] = t["mean_chars_all"] / t["mean_chars_chinese"]

    print(t.round(3).to_string())
    p = REV_TABLES / "table1_charcount_dual.csv"
    t.round(4).to_csv(p, encoding="utf-8-sig")
    print(f"\n  Saved: {p}")
    return t


def task_0_2(item_df):
    print("\n" + "=" * 74)
    print("0.2  CABI under both conventions (formal robustness analysis)")
    print("=" * 74)

    s_cjk = build_scale_level(item_df, char_col="char_cjk")
    s_all = build_scale_level(item_df, char_col="char_all")

    cabi_cjk = compute_cabi(s_cjk)
    cabi_all = compute_cabi(s_all)

    out = pd.DataFrame({
        "norm_rt_chinese": s_cjk["norm_reading_time"],
        "norm_rt_all": s_all["norm_reading_time"],
        "norm_readability": s_cjk["norm_readability"],
        "norm_abstraction": s_cjk["norm_abstraction"],
        "norm_mismatch": s_cjk["norm_mismatch"],
        "CABI_chinese": cabi_cjk,
        "CABI_all": cabi_all,
    })
    out["rank_chinese"] = out["CABI_chinese"].rank(ascending=False).astype(int)
    out["rank_all"] = out["CABI_all"].rank(ascending=False).astype(int)
    out["abs_diff"] = (out["CABI_chinese"] - out["CABI_all"]).abs()
    out["rank_changed"] = out["rank_chinese"] != out["rank_all"]
    out = out.sort_values("CABI_chinese", ascending=False)

    rho, p_rho = stats.spearmanr(out["CABI_chinese"], out["CABI_all"])
    n_changed = int(out["rank_changed"].sum())
    max_diff = out["abs_diff"].max()
    argmax = out["abs_diff"].idxmax()

    print(out.round(4).to_string())
    print(f"\n  Spearman rho (CABI_chinese vs CABI_all) = {rho:.4f}  (p = {p_rho:.2e})")
    print(f"  Rank positions changed : {n_changed}/8")
    print(f"  Max |CABI difference|  : {max_diff:.4f}  ({argmax})")

    p = REV_TABLES / "table_charcount_convention_robustness.csv"
    out.round(4).to_csv(p, encoding="utf-8-sig")
    print(f"\n  Saved: {p}")
    return out, rho, n_changed, max_diff, argmax


def task_0_4(item_df):
    print("\n" + "=" * 74)
    print("0.4  Reading-speed constant invariance (0.20 / 0.30 / 0.40 s/char)")
    print("=" * 74)

    rows = {}
    for c in [0.20, 0.30, 0.40]:
        s = build_scale_level(item_df, char_col="char_cjk", sec_per_char=c)
        rows[f"CABI_{c:.2f}s"] = compute_cabi(s)
    out = pd.DataFrame(rows).loc[SCALE_ORDER]
    for c in [0.20, 0.30, 0.40]:
        out[f"rank_{c:.2f}s"] = out[f"CABI_{c:.2f}s"].rank(ascending=False).astype(int)
    out = out.sort_values("CABI_0.30s", ascending=False)

    cabi_cols = [f"CABI_{c:.2f}s" for c in [0.20, 0.30, 0.40]]
    spread = out[cabi_cols].max(axis=1) - out[cabi_cols].min(axis=1)
    max_spread = spread.max()
    identical = bool(np.allclose(out[cabi_cols].values,
                                 out[cabi_cols[0]].values[:, None], atol=1e-12))

    print(out.round(6).to_string())
    print(f"\n  Max spread across the three constants : {max_spread:.2e}")
    print(f"  All three CABI vectors identical      : {identical}")
    print("  Reason: reading_time is min-max normalised before weighting, so a")
    print("  positive linear rescaling of the constant cancels exactly.")

    p = REV_TABLES / "table_reading_speed_invariance.csv"
    out.round(6).to_csv(p, encoding="utf-8-sig")
    print(f"\n  Saved: {p}")
    return out, max_spread, identical


def main():
    print("Revision task 0: character-counting convention")
    print("#" * 74)
    REV_TABLES.mkdir(parents=True, exist_ok=True)

    item_df = build_item_level()
    print(f"Loaded {len(item_df)} items across {item_df['scale'].nunique()} scales\n")

    task_0_1(item_df)
    task_0_2(item_df)
    task_0_4(item_df)

    print("\n" + "#" * 74)
    print("Task 0 complete.")


if __name__ == "__main__":
    main()
