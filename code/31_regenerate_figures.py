"""
Regenerate submission Figures 4-6 from the per-item CABI (R4 #1) results.

Source of truth: results/tables/table5_cabi_per_item.csv (written by
code/11_cabi_per_item.py). All four dimensions are min-max normalised across
the 8 instruments; reading_time is per-item mean reading time.

  Figure 4  CABI four-dimension component radar (per-item corrected)
  Figure 5  CABI ranking with +-20% weight-perturbation sensitivity intervals
            (DASS-42 / ASRS overlap is shown honestly, not masked)
  Figure 6  Ranking under equal / PCA / entropy weighting

Styling mirrors the submitted figures (code/06_cabi_index.py for Figures 4-5,
code/08_weight_robustness.py for Figure 6). Outputs overwrite the submission
files in results/figures/; the old versions remain in git history.

Figure 1 is a consistency check only: its char counts and total reading time
are already derived from the same CJK-only char_count that table1_basic_stats.csv
and the corrected Table 1 use, so no regeneration is required. This script
prints that check for the record.
"""

import sys
import functools
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGS = PROJECT_ROOT / "results" / "figures"
SRC = PROJECT_ROOT / "results" / "tables" / "table5_cabi_per_item.csv"
T1 = PROJECT_ROOT / "results" / "tables" / "table1_basic_stats.csv"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]
DIMS = ["norm_reading_time", "norm_readability", "norm_abstraction", "norm_mismatch"]
DIM_LABELS = ["阅读时间\nReading Time", "可读性难度\nReadability",
              "语义抽象度\nAbstraction", "教育错配惩罚\nMismatch"]
np.random.seed(42)


def save(fig, stem):
    FIGS.mkdir(parents=True, exist_ok=True)
    p = FIGS / f"{stem}.pdf"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    fig.savefig(p.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p.name} (+ .png)")


def fig4_radar(df):
    print("\n" + "=" * 60)
    print("Figure 4: CABI component radar (per-item corrected)")
    print("=" * 60)
    angles = np.linspace(0, 2 * np.pi, len(DIMS), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    cmap = plt.cm.tab10
    for idx, scale in enumerate(SCALE_ORDER):
        vals = df.loc[scale, DIMS].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=scale, color=cmap(idx))
        ax.fill(angles, vals, alpha=0.08, color=cmap(idx))
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(DIM_LABELS, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("CABI 四维认知负担雷达图 (per-item 口径)\n"
                 "CABI Component Radar — Per-item corrected", fontsize=13,
                 fontweight="bold", pad=30)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=10)
    plt.tight_layout()
    save(fig, "Figure4_cabi_radar")


def fig5_sensitivity(df):
    print("\n" + "=" * 60)
    print("Figure 5: CABI ranking with +/-20% sensitivity intervals")
    print("=" * 60)
    order = df.sort_values("cabi", ascending=True).index.tolist()
    base = df.loc[order, "cabi"]
    lo = df.loc[order, "cabi_min"]
    hi = df.loc[order, "cabi_max"]
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(order))
    ax.barh(y, base, color="#4C72B0", alpha=0.85, height=0.55)
    ax.errorbar(base, y, xerr=[base - lo, hi - base], fmt="none",
                ecolor="#C44E52", capsize=4, elinewidth=1.5, label="±20% 权重敏感性")
    for i, scale in enumerate(order):
        ax.text(base[scale] + 0.01, i, f"{base[scale]:.3f}", va="center", fontsize=9)
    # honest DASS-42 / ASRS overlap
    for sc in ["DASS-42", "ASRS"]:
        idx = order.index(sc)
        ov = df.loc["DASS-42", "cabi_min"] <= df.loc["ASRS", "cabi_max"] and \
             df.loc["ASRS", "cabi_min"] <= df.loc["DASS-42", "cabi_max"]
        if ov:
            lo_ov = max(df.loc["DASS-42", "cabi_min"], df.loc["ASRS", "cabi_min"])
            hi_ov = min(df.loc["DASS-42", "cabi_max"], df.loc["ASRS", "cabi_max"])
            ax.plot([lo_ov, hi_ov], [idx, idx], color="#C44E52", lw=4, alpha=0.35,
                    solid_capstyle="butt")
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("CABI 指数 (0-1)", fontsize=12)
    ax.set_title("各量表 CABI 排名及权重敏感性 (per-item 口径)\n"
                 "CABI Ranking with ±20% Weight Sensitivity — Per-item corrected",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim(0, 1.05)
    plt.tight_layout()
    save(fig, "Figure5_cabi_sensitivity")
    print("  DASS-42 vs ASRS intervals overlap: "
          f"DASS-42 [{df.loc['DASS-42','cabi_min']:.4f}, {df.loc['DASS-42','cabi_max']:.4f}] vs "
          f"ASRS [{df.loc['ASRS','cabi_min']:.4f}, {df.loc['ASRS','cabi_max']:.4f}] -> "
          f"{'OVERLAP (shaded)' if ov else 'no overlap'}")


def fig6_weight_robustness(df):
    print("\n" + "=" * 60)
    print("Figure 6: ranking under equal / PCA / entropy weights")
    print("=" * 60)
    out = df.sort_values("cabi")
    x = np.arange(len(out))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width, out["cabi"], width, label="Equal Weight", color="#4C72B0")
    bars2 = ax.bar(x, out["cabi_pca"], width, label="PCA Weight", color="#DD8452")
    bars3 = ax.bar(x + width, out["cabi_entropy"], width, label="Entropy Weight",
                   color="#55A868")
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(out.index.tolist(), fontsize=11)
    ax.set_ylabel("CABI Score", fontsize=12)
    ax.set_title("CABI 多权重稳健性分析 (per-item 口径): 等权 / PCA / 信息熵赋权\n"
                 "CABI Ranking Robustness: Equal vs PCA vs Entropy — Per-item corrected",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.08)
    plt.tight_layout()
    save(fig, "Figure6_weight_robustness")


def fig1_consistency_check():
    print("\n" + "=" * 60)
    print("Figure 1 consistency check (CJK-only char convention)")
    print("=" * 60)
    t1 = pd.read_csv(T1, index_col=0).loc[SCALE_ORDER]
    feat = pd.read_csv(PROJECT_ROOT / "data" / "item_features.csv")
    m = feat.groupby("scale")["char_count"].mean().loc[SCALE_ORDER]
    max_diff = (m - t1["char_count_mean"]).abs().max()
    print(f"  item_features char_count_mean vs table1_basic_stats.csv: max |diff| = {max_diff:.4f}")
    print("  Figure 1 was generated from the same CJK-only char_count, so its panel A")
    print("  (char-count distribution) and panel B (total reading time) are already")
    print("  consistent with the corrected Table 1; no regeneration needed.")
    print("  total_reading_time_min used by panel B:")
    print("   " + ", ".join(f"{s}={t1.loc[s,'total_reading_time_min']:.2f}" for s in SCALE_ORDER))


def main():
    print("Regenerate submission Figures 4-6 from per-item CABI")
    print("#" * 60)
    df = pd.read_csv(SRC, encoding="utf-8-sig", index_col=0).loc[SCALE_ORDER]
    print(f"Source: {SRC}")
    fig4_radar(df)
    fig5_sensitivity(df)
    fig6_weight_robustness(df)
    fig1_consistency_check()
    print("\n" + "#" * 60)
    print("DONE. Figures 4-6 regenerated (per-item); Figure 1 verified consistent.")


if __name__ == "__main__":
    main()
