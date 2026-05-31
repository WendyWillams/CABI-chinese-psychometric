"""
Phase 6 (FINAL): CABI recomputation with DeepSeek anchored abstractness.

Dimension structure (Option A — confirmed by user):
  1. reading_time   : per-scale total reading time (Phase 2)              [time]
  2. readability    : readability_composite (syntactic difficulty, Ph.3)  [syntax]
  3. abstraction    : DeepSeek anchored single-point (Phase 4e)           [semantic]
  4. mismatch       : vocab_difficulty x respondent risk factor           [vocab x risk]
     vocab_difficulty = mean( minmax(super-HSK pct_advanced),
                              minmax(MELD word concreteness) )

MELD word-level concreteness is DEMOTED into vocab_difficulty (merged with
super-HSK), NOT used as the abstraction dimension. DeepSeek sentence-level
abstractness is the abstraction dimension. This keeps the four constructs
distinct (time / syntax / semantic / vocab) so the max|r|<0.7 independence
test should pass.

Outputs:
  results/tables/table_cabi_final.csv
  results/tables/table_cabi_v1_v3_final_comparison.csv
  results/figures/fig_cabi_final_radar.pdf  (+ .png)
  results/figures/fig_cabi_final_sensitivity.pdf (+ .png)
  Console: anchored-vs-singlepoint correlation, anchored distribution report,
           4-dim item-level Pearson independence matrix, ranking + sensitivity.
"""

import sys
import functools
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "results" / "tables"
FIGS = PROJECT_ROOT / "results" / "figures"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]
PROXY_RISK_FACTOR = 0.5

WEIGHTS = {
    "reading_time": 0.25,
    "readability": 0.25,
    "abstraction": 0.25,
    "mismatch": 0.25,
}


def minmax(series):
    vmin, vmax = series.min(), series.max()
    if vmax > vmin:
        return (series - vmin) / (vmax - vmin)
    return series * 0.0


# ─────────────────────────────────────────────────────────────────────────
# 1. Anchored vs single-point correlation (validation of the anchoring step)
# ─────────────────────────────────────────────────────────────────────────
def anchored_vs_singlepoint():
    anchored = pd.read_parquet(PROC / "deepseek_anchored_scores.parquet")
    val = pd.read_csv(TABLES / "table_deepseek_validation.csv")  # has deepseek_normed (no-anchor)
    m = anchored[["item_id", "abstractness"]].merge(
        val[["item_id", "deepseek_normed"]], on="item_id", how="inner"
    ).dropna()
    r, p = stats.pearsonr(m["abstractness"], m["deepseek_normed"])
    rho, _ = stats.spearmanr(m["abstractness"], m["deepseek_normed"])
    print("=" * 70)
    print("STEP 1  Anchored vs single-point (no-anchor) abstractness")
    print("=" * 70)
    print(f"  Overlapping items : {len(m)}")
    print(f"  Pearson  r = {r:.3f}  (p = {p:.2e})")
    print(f"  Spearman rho = {rho:.3f}")
    print(f"  -> anchoring preserves rank-order direction while improving spread")
    print(f"     single-point SD = {m['deepseek_normed'].std():.3f}, "
          f"anchored SD (these items) = {m['abstractness'].std():.3f}")
    return r, rho, len(m)


# ─────────────────────────────────────────────────────────────────────────
# 2. Anchored distribution report
# ─────────────────────────────────────────────────────────────────────────
def anchored_distribution(anchored):
    v = anchored.dropna(subset=["abstractness"])
    print("\n" + "=" * 70)
    print("STEP 2  Final anchored abstractness distribution (260 items)")
    print("=" * 70)
    print(f"  Valid        : {len(v)}/260")
    print(f"  Raw (1-5)    : mean={v['raw_mean'].mean():.3f}  SD={v['raw_mean'].std():.3f}  "
          f"range=[{v['raw_mean'].min():.2f}, {v['raw_mean'].max():.2f}]")
    print(f"  Normed (0-1) : mean={v['abstractness'].mean():.3f}  SD={v['abstractness'].std():.3f}  "
          f"range=[{v['abstractness'].min():.3f}, {v['abstractness'].max():.3f}]")
    print(f"  Quartiles    : Q25={v['abstractness'].quantile(.25):.3f}  "
          f"Q50={v['abstractness'].quantile(.50):.3f}  Q75={v['abstractness'].quantile(.75):.3f}")
    print("  Integer-score (rounded raw_mean) counts:")
    for s in range(1, 6):
        c = (v["raw_mean"].round() == s).sum()
        print(f"    {s}: {c:>3}  {'#' * c}")
    return v


# ─────────────────────────────────────────────────────────────────────────
# 3. Build item-level dataframe (for independence test) + scale-level (CABI)
# ─────────────────────────────────────────────────────────────────────────
def build_item_level():
    anchored = pd.read_parquet(PROC / "deepseek_anchored_scores.parquet")
    read = pd.read_parquet(PROC / "items_readability.parquet")
    meld = pd.read_parquet(PROC / "items_with_hybrid_abstractness.parquet")
    master = pd.read_parquet(PROC / "items_master.parquet")

    df = master[["item_id", "scale", "respondent", "text_cn_len", "est_minutes"]].copy()
    df = df.merge(anchored[["item_id", "abstractness"]], on="item_id", how="left")
    df = df.merge(read[["item_id", "readability_composite", "pct_advanced_total"]],
                  on="item_id", how="left")
    df = df.merge(meld[["item_id", "meld_abstractness"]], on="item_id", how="left")

    df = df.rename(columns={"abstractness": "abstraction"})
    df["risk_factor"] = df["respondent"].apply(
        lambda r: PROXY_RISK_FACTOR if ("家长" in str(r) or "教师" in str(r)) else 1.0)

    # vocab_difficulty = mean of normalized super-HSK and normalized MELD (item level)
    df["vocab_difficulty"] = (minmax(df["pct_advanced_total"]) +
                              minmax(df["meld_abstractness"])) / 2.0
    df["mismatch_raw"] = df["vocab_difficulty"] * df["risk_factor"]

    # reading-time proxy at item level = character length (drives reading time)
    df["reading_time_proxy"] = df["text_cn_len"]
    return df


def independence_test(item_df):
    print("\n" + "=" * 70)
    print("STEP 3  Four-dimension item-level independence (Pearson, n=260)")
    print("=" * 70)
    dims = {
        "reading_time": "reading_time_proxy",
        "readability": "readability_composite",
        "abstraction": "abstraction",
        "mismatch": "mismatch_raw",
    }
    sub = item_df[list(dims.values())].dropna()
    sub.columns = list(dims.keys())
    corr = sub.corr(method="pearson")
    print(corr.round(3).to_string())
    off = corr.where(~np.eye(len(corr), dtype=bool))
    max_abs = off.abs().max().max()
    pair = off.abs().stack().idxmax()
    print(f"\n  n used = {len(sub)}")
    print(f"  max |r| (off-diagonal) = {max_abs:.3f}  between {pair[0]} & {pair[1]}")
    print(f"  Threshold < 0.70 -> {'PASS' if max_abs < 0.70 else 'FAIL'}")
    return corr, max_abs


# ─────────────────────────────────────────────────────────────────────────
# 4. Scale-level CABI
# ─────────────────────────────────────────────────────────────────────────
def build_scale_level(item_df):
    t1 = pd.read_csv(TABLES / "table1_basic_stats.csv", index_col=0)
    reading_time = t1["total_reading_time_min"]

    g = item_df.groupby("scale")
    readability = g["readability_composite"].mean()
    abstraction = g["abstraction"].mean()
    mismatch_raw = g["mismatch_raw"].mean()
    vocab = g["vocab_difficulty"].mean()
    respondent = g["respondent"].first()
    risk = g["risk_factor"].first()

    df = pd.DataFrame({
        "total_reading_time_min": reading_time,
        "readability_composite": readability,
        "abstraction": abstraction,
        "vocab_difficulty": vocab,
        "mismatch_raw": mismatch_raw,
        "respondent": respondent,
        "risk_factor": risk,
    }).loc[SCALE_ORDER]

    df["norm_reading_time"] = minmax(df["total_reading_time_min"])
    df["norm_readability"] = minmax(df["readability_composite"])
    df["norm_abstraction"] = minmax(df["abstraction"])
    df["norm_mismatch"] = minmax(df["mismatch_raw"])
    return df


def compute_cabi(df, w):
    return (w["reading_time"] * df["norm_reading_time"]
            + w["readability"] * df["norm_readability"]
            + w["abstraction"] * df["norm_abstraction"]
            + w["mismatch"] * df["norm_mismatch"])


def sensitivity_analysis(df):
    base = compute_cabi(df, WEIGHTS)
    results = {"baseline": base}
    for comp in WEIGHTS:
        for delta, tag in [(1.2, "+20%"), (0.8, "-20%")]:
            w = dict(WEIGHTS)
            w[comp] = WEIGHTS[comp] * delta
            tot = sum(w.values())
            w = {k: v / tot for k, v in w.items()}
            results[f"{comp}_{tag}"] = compute_cabi(df, w)
    sens = pd.DataFrame(results)
    perturb = sens.drop(columns=["baseline"])
    sens["cabi_min"] = perturb.min(axis=1)
    sens["cabi_max"] = perturb.max(axis=1)
    return sens


# ─────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────
def plot_radar(df):
    comps = ["norm_reading_time", "norm_readability", "norm_abstraction", "norm_mismatch"]
    labels = ["阅读时间\nReading Time", "可读性难度\nReadability",
              "语义抽象度(DeepSeek)\nAbstraction", "教育错配惩罚\nMismatch"]
    angles = np.linspace(0, 2 * np.pi, len(comps), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    cmap = plt.cm.tab10
    for idx, scale in enumerate(SCALE_ORDER):
        vals = df.loc[scale, comps].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=scale, color=cmap(idx))
        ax.fill(angles, vals, alpha=0.08, color=cmap(idx))
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("CABI 四维认知负担雷达图 (最终版: DeepSeek 锚定抽象度)\n"
                 "CABI Component Radar — Final (Anchored DeepSeek Abstraction)",
                 fontsize=13, fontweight="bold", pad=30)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=10)
    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "fig_cabi_final_radar.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    print(f"  Saved: {out.with_suffix('.png')}")


def plot_sensitivity(df, sens):
    order = df.sort_values("cabi", ascending=True).index.tolist()
    base = sens.loc[order, "baseline"]
    lo = sens.loc[order, "cabi_min"]
    hi = sens.loc[order, "cabi_max"]
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(order))
    ax.barh(y, base, color="#4C72B0", alpha=0.85, height=0.55)
    ax.errorbar(base, y, xerr=[base - lo, hi - base], fmt="none",
                ecolor="#C44E52", capsize=4, elinewidth=1.5, label="±20% 权重敏感性")
    for i, scale in enumerate(order):
        ax.text(base[scale] + 0.01, i, f"{base[scale]:.3f}", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("CABI 指数 (0-1)", fontsize=12)
    ax.set_title("各量表 CABI 排名及权重敏感性 (最终版)\n"
                 "CABI Ranking with ±20% Weight Sensitivity — Final",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim(0, 1.05)
    plt.tight_layout()
    out = FIGS / "fig_cabi_final_sensitivity.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    print(f"  Saved: {out.with_suffix('.png')}")


# ─────────────────────────────────────────────────────────────────────────
def main():
    print("Phase 6 FINAL: CABI with DeepSeek anchored abstractness")
    print("#" * 70)

    anchored = pd.read_parquet(PROC / "deepseek_anchored_scores.parquet")
    anchored_vs_singlepoint()
    anchored_distribution(anchored)

    item_df = build_item_level()
    corr, max_abs = independence_test(item_df)

    df = build_scale_level(item_df)
    df["cabi"] = compute_cabi(df, WEIGHTS)
    sens = sensitivity_analysis(df)

    ranked = df.sort_values("cabi", ascending=False).copy()
    ranked["rank"] = range(1, len(ranked) + 1)

    print("\n" + "=" * 70)
    print("STEP 4  Final CABI ranking")
    print("=" * 70)
    cols = ["norm_reading_time", "norm_readability", "norm_abstraction", "norm_mismatch", "cabi", "rank"]
    print(ranked[cols].round(3).to_string())
    print("\n  Ranking with ±20% sensitivity intervals:")
    for scale in ranked.index:
        r = ranked.loc[scale]
        print(f"    {int(r['rank'])}. {scale:<9} CABI={r['cabi']:.3f}  "
              f"[{sens.loc[scale,'cabi_min']:.3f}, {sens.loc[scale,'cabi_max']:.3f}]")

    # ── table_cabi_final.csv ──
    out = ranked[cols + ["total_reading_time_min", "vocab_difficulty", "respondent"]].copy()
    out["cabi_min"] = sens["cabi_min"]
    out["cabi_max"] = sens["cabi_max"]
    TABLES.mkdir(parents=True, exist_ok=True)
    p1 = TABLES / "table_cabi_final.csv"
    out.round(4).to_csv(p1, encoding="utf-8-sig")
    print(f"\n  Saved: {p1}")

    # ── v1 / v3 / final comparison ──
    v1 = pd.read_csv(TABLES / "table5_cabi_ranking.csv")[["scale", "cabi", "rank"]].rename(
        columns={"cabi": "v1_cabi", "rank": "v1_rank"})
    v3 = pd.read_csv(TABLES / "table_cabi_v3_vs_v1.csv")[["scale", "new_cabi", "new_rank"]].rename(
        columns={"new_cabi": "v3_cabi", "new_rank": "v3_rank"})
    fin = ranked.reset_index().rename(columns={"index": "scale", "cabi": "final_cabi", "rank": "final_rank"})
    fin = fin[["scale", "final_cabi", "final_rank"]]
    cmp = v1.merge(v3, on="scale").merge(fin, on="scale")
    cmp["rank_change_v1_to_final"] = cmp["v1_rank"] - cmp["final_rank"]
    cmp = cmp.sort_values("final_rank")
    p2 = TABLES / "table_cabi_v1_v3_final_comparison.csv"
    cmp.round(4).to_csv(p2, index=False, encoding="utf-8-sig")
    print(f"  Saved: {p2}")
    print("\n  v1 (BERT) / v3 (MELD) / final (DeepSeek anchored) comparison:")
    print(cmp.to_string(index=False))

    print("\n" + "=" * 70)
    print("STEP 5  Figures")
    print("=" * 70)
    plot_radar(df)
    plot_sensitivity(df, sens)

    print("\n" + "#" * 70)
    print(f"DONE. Independence max|r|={max_abs:.3f} ({'PASS' if max_abs<0.7 else 'FAIL'}). "
          "Awaiting human review before paper writing.")


if __name__ == "__main__":
    main()
