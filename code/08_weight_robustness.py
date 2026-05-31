"""
Phase 6b: Multi-weight robustness analysis for CABI.

Three weighting schemes:
  1. Equal weight     (0.25 each — baseline from Phase 6)
  2. PCA weight       (proportion of variance explained by PC1 loadings²)
  3. Entropy weight   (information-entropy method: higher weight → more dispersed dimension)

Outputs:
  results/tables/table_weight_robustness.csv   — ranking comparison
  results/figures/fig_weight_robustness.pdf/png — grouped bar chart
  Console: weight vectors, rankings, Spearman correlations between schemes
"""

import sys
import functools
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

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
DIMS = ["norm_reading_time", "norm_readability", "norm_abstraction", "norm_mismatch"]
DIM_LABELS = ["reading_time", "readability", "abstraction", "mismatch"]


def minmax(series):
    vmin, vmax = series.min(), series.max()
    if vmax > vmin:
        return (series - vmin) / (vmax - vmin)
    return series * 0.0


# ── Reuse data-loading from 16_cabi_final ──
def build_scale_df():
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
    df["vocab_difficulty"] = (minmax(df["pct_advanced_total"]) +
                              minmax(df["meld_abstractness"])) / 2.0
    df["mismatch_raw"] = df["vocab_difficulty"] * df["risk_factor"]

    t1 = pd.read_csv(TABLES / "table1_basic_stats.csv", index_col=0)
    reading_time = t1["total_reading_time_min"]

    g = df.groupby("scale")
    scale_df = pd.DataFrame({
        "total_reading_time_min": reading_time,
        "readability_composite": g["readability_composite"].mean(),
        "abstraction": g["abstraction"].mean(),
        "mismatch_raw": g["mismatch_raw"].mean(),
    }).loc[SCALE_ORDER]

    scale_df["norm_reading_time"] = minmax(scale_df["total_reading_time_min"])
    scale_df["norm_readability"] = minmax(scale_df["readability_composite"])
    scale_df["norm_abstraction"] = minmax(scale_df["abstraction"])
    scale_df["norm_mismatch"] = minmax(scale_df["mismatch_raw"])
    return scale_df


# ── Weighting schemes ──
def equal_weights():
    return np.array([0.25, 0.25, 0.25, 0.25])


def pca_weights(X):
    """Weight each dimension by its squared loading on PC1 (normalized)."""
    pca = PCA(n_components=min(X.shape))
    pca.fit(X)
    loadings = pca.components_[0]
    w = loadings ** 2
    w = w / w.sum()
    return w, pca.explained_variance_ratio_


def entropy_weights(X):
    """
    Information-entropy weighting (Shannon).
    More dispersed dimensions get higher weight.
    """
    X_pos = X.copy()
    X_pos[X_pos <= 0] = 1e-10
    row_sums = X_pos.sum(axis=0, keepdims=True)
    P = X_pos / row_sums
    n = X.shape[0]
    k = 1.0 / np.log(n)
    E = -k * np.sum(P * np.log(P + 1e-30), axis=0)
    D = 1.0 - E
    w = D / D.sum()
    return w, E


def compute_cabi(df, w_arr):
    return (w_arr[0] * df["norm_reading_time"]
            + w_arr[1] * df["norm_readability"]
            + w_arr[2] * df["norm_abstraction"]
            + w_arr[3] * df["norm_mismatch"])


def main():
    print("=" * 70)
    print("Phase 6b: Multi-weight robustness analysis")
    print("=" * 70)

    df = build_scale_df()
    X = df[DIMS].values

    # 1. Equal
    w_eq = equal_weights()

    # 2. PCA
    w_pca, var_ratio = pca_weights(X)

    # 3. Entropy
    w_ent, E = entropy_weights(X)

    # Print weight vectors
    print("\n── Weight vectors ──")
    header = f"{'Dimension':<16} {'Equal':>8} {'PCA':>8} {'Entropy':>8}"
    print(header)
    print("-" * len(header))
    for i, lab in enumerate(DIM_LABELS):
        print(f"{lab:<16} {w_eq[i]:>8.4f} {w_pca[i]:>8.4f} {w_ent[i]:>8.4f}")

    print(f"\nPCA explained variance ratio (all PCs): {np.round(var_ratio, 4)}")
    print(f"Entropy values E: {dict(zip(DIM_LABELS, np.round(E, 4)))}")

    # Compute CABI under each scheme
    df["cabi_equal"] = compute_cabi(df, w_eq)
    df["cabi_pca"] = compute_cabi(df, w_pca)
    df["cabi_entropy"] = compute_cabi(df, w_ent)

    df["rank_equal"] = df["cabi_equal"].rank(ascending=False).astype(int)
    df["rank_pca"] = df["cabi_pca"].rank(ascending=False).astype(int)
    df["rank_entropy"] = df["cabi_entropy"].rank(ascending=False).astype(int)

    # Sort by equal-weight rank for display
    out = df.sort_values("rank_equal")
    cols = ["cabi_equal", "rank_equal", "cabi_pca", "rank_pca", "cabi_entropy", "rank_entropy"]

    print("\n── Ranking comparison ──")
    print(out[cols].round(4).to_string())

    # PHQ-9 stability
    phq_ranks = {
        "Equal": int(df.loc["PHQ-9", "rank_equal"]),
        "PCA": int(df.loc["PHQ-9", "rank_pca"]),
        "Entropy": int(df.loc["PHQ-9", "rank_entropy"]),
    }
    print(f"\n── PHQ-9 rank stability ──")
    for scheme, r in phq_ranks.items():
        tag = "✓ Top 3" if r <= 3 else "✗ NOT Top 3"
        print(f"  {scheme:<10} rank = {r}  {tag}")
    all_top3 = all(r <= 3 for r in phq_ranks.values())
    print(f"  Stable in Top 3 across all schemes: {'YES' if all_top3 else 'NO'}")

    # Spearman rank correlations between schemes
    print("\n── Spearman rank correlation between weighting schemes ──")
    schemes = {"Equal": df["cabi_equal"], "PCA": df["cabi_pca"], "Entropy": df["cabi_entropy"]}
    scheme_names = list(schemes.keys())
    corr_matrix = pd.DataFrame(np.ones((3, 3)), index=scheme_names, columns=scheme_names)
    for i in range(3):
        for j in range(i + 1, 3):
            rho, p = stats.spearmanr(schemes[scheme_names[i]], schemes[scheme_names[j]])
            corr_matrix.iloc[i, j] = rho
            corr_matrix.iloc[j, i] = rho
    print(corr_matrix.round(4).to_string())

    print("\nPairwise details:")
    for i in range(3):
        for j in range(i + 1, 3):
            rho, p = stats.spearmanr(schemes[scheme_names[i]], schemes[scheme_names[j]])
            print(f"  {scheme_names[i]} vs {scheme_names[j]}: rho = {rho:.4f}, p = {p:.4f}")

    # Save table
    TABLES.mkdir(parents=True, exist_ok=True)
    save_df = out[cols + list(DIMS)].copy()
    save_df.index.name = "scale"
    p1 = TABLES / "table_weight_robustness.csv"
    save_df.round(4).to_csv(p1, encoding="utf-8-sig")
    print(f"\nSaved: {p1}")

    # Plot
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(out))
    width = 0.25
    scales = out.index.tolist()

    bars1 = ax.bar(x - width, out["cabi_equal"], width, label="Equal Weight", color="#4C72B0")
    bars2 = ax.bar(x, out["cabi_pca"], width, label="PCA Weight", color="#DD8452")
    bars3 = ax.bar(x + width, out["cabi_entropy"], width, label="Entropy Weight", color="#55A868")

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(scales, fontsize=11)
    ax.set_ylabel("CABI Score", fontsize=12)
    ax.set_title("CABI Ranking Robustness: Equal vs PCA vs Entropy Weighting\n"
                 "CABI 多权重稳健性分析：等权 / PCA / 信息熵赋权",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    p2 = FIGS / "fig_weight_robustness.pdf"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    fig.savefig(p2.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p2}")
    print(f"Saved: {p2.with_suffix('.png')}")

    print("\n" + "=" * 70)
    print("DONE. Multi-weight robustness analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
