"""
Phase 11: CABI recomputed with PER-ITEM reading time — R4 point 1.

R4 #1: CABI is presented as a per-item cognitive-density index (manuscript
Section 2.7), but the submitted reading_time dimension used each instrument's
TOTAL reading time. SCL-90 — the instrument with the SHORTEST items
(2.76 s/item, per manuscript Table 1) — scored 1.00 on that dimension purely
because it has 90 items. One quarter of CABI therefore acted as an
instrument-length penalty rather than a per-item density signal.

Fix: reading_time[scale] = 0.30 x mean_char_count(scale), then min-max
normalised across the 8 instruments. The other three dimensions are unchanged
from the submitted convention (scale-mean of item features, min-max across the
8 instruments).

Data sources (public, de-identified — reproducible from the repo alone):
  data/item_features.csv               260 items. mismatch has 25 NaN (missing
                                       MELD / syntactic coverage) -> pairwise
                                       n = 235, the same n as submitted Table 4.
                                       NaN are skipped in each scale's mean.
  results/tables/table1_basic_stats.csv  cross-checks the char-count convention
                                       (item_features.csv char_count reproduces
                                       the table1 means exactly; CJK-only).

Sensitivity: +/-20% on each weight with renormalisation (8 perturbations), CABI
interval = min/max — same method as submitted Section 3.9.
PCA and entropy weighting reuse the logic of code/08_weight_robustness.py.

Outputs:
  results/tables/table5_cabi_per_item.csv
  Console: full table, DASS-42/ASRS overlap report, PCA/entropy robustness.
"""

import sys
import functools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES = PROJECT_ROOT / "data" / "item_features.csv"
TABLE1 = PROJECT_ROOT / "results" / "tables" / "table1_basic_stats.csv"
OUT = PROJECT_ROOT / "results" / "tables" / "table5_cabi_per_item.csv"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]
READING_SPEED_SEC_PER_CHAR = 0.30
DIMS = ["norm_reading_time", "norm_readability", "norm_abstraction", "norm_mismatch"]
DIM_LABELS = ["reading_time", "readability", "abstraction", "mismatch"]
EQUAL_WEIGHTS = np.array([0.25, 0.25, 0.25, 0.25])


def minmax(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0.0


def build_scale_df() -> pd.DataFrame:
    """Scale-level table with the corrected (per-item) reading_time dimension."""
    feat = pd.read_csv(FEATURES)
    if len(feat) != 260:
        raise SystemExit(f"Expected 260 items in item_features.csv, found {len(feat)}")

    # Reading time: 0.30 x mean char_count per scale (per-item density).
    # item_features char_count uses the same convention as table1_basic_stats.csv
    # (verified: means agree to < 0.001).
    g = feat.groupby("scale")
    rt_per_item = READING_SPEED_SEC_PER_CHAR * g["char_count"].mean().loc[SCALE_ORDER]

    # Other three dimensions: scale-mean of item features, min-max across scales.
    # mismatch has 25 NaN -> each scale mean is taken over its valid items
    # (pairwise n = 235), the submitted Table 4 convention.
    readability = g["readability_composite"].mean().loc[SCALE_ORDER]
    abstraction = g["abstraction"].mean().loc[SCALE_ORDER]
    mismatch = g["mismatch"].mean().loc[SCALE_ORDER]

    df = pd.DataFrame({
        "n_items": g.size().loc[SCALE_ORDER],
        "mean_char_count": g["char_count"].mean().loc[SCALE_ORDER],
        "reading_time_sec_per_item": rt_per_item,
        "readability_composite": readability,
        "abstraction": abstraction,
        "mismatch_raw": mismatch,
        "n_valid_mismatch": g["mismatch"].count().loc[SCALE_ORDER],
    })

    df["norm_reading_time"] = minmax(df["reading_time_sec_per_item"])
    df["norm_readability"] = minmax(df["readability_composite"])
    df["norm_abstraction"] = minmax(df["abstraction"])
    df["norm_mismatch"] = minmax(df["mismatch_raw"])
    return df


def compute_cabi(df: pd.DataFrame, w: np.ndarray) -> pd.Series:
    return (w[0] * df["norm_reading_time"]
            + w[1] * df["norm_readability"]
            + w[2] * df["norm_abstraction"]
            + w[3] * df["norm_mismatch"])


# ─────────────────────────────────────────────────────────────────────────
# Weighting schemes (logic from code/08_weight_robustness.py)
# ─────────────────────────────────────────────────────────────────────────
def sensitivity_intervals(df: pd.DataFrame, w0: np.ndarray = EQUAL_WEIGHTS):
    """+/-20% on one weight at a time, renormalised; interval = min/max of the 8."""
    cols = {}
    for i in range(4):
        for delta, tag in [(1.2, "+20%"), (0.8, "-20%")]:
            w = w0.copy()
            w[i] *= delta
            w = w / w.sum()
            cols[f"{DIM_LABELS[i]}_{tag}"] = compute_cabi(df, w)
    sens = pd.DataFrame(cols, index=df.index)
    return sens


def pca_weights(X: np.ndarray):
    pca = PCA(n_components=min(X.shape))
    pca.fit(X)
    w = pca.components_[0] ** 2
    return w / w.sum(), pca.explained_variance_ratio_


def entropy_weights(X: np.ndarray):
    X_pos = X.copy()
    X_pos[X_pos <= 0] = 1e-10
    P = X_pos / X_pos.sum(axis=0, keepdims=True)
    k = 1.0 / np.log(X.shape[0])
    E = -k * np.sum(P * np.log(P + 1e-30), axis=0)
    D = 1.0 - E
    return D / D.sum(), E


# ─────────────────────────────────────────────────────────────────────────
def main():
    print("Phase 11: CABI with PER-ITEM reading time (R4 #1)")
    print("#" * 74)

    df = build_scale_df()

    # ── cross-check: char_count convention vs table1_basic_stats.csv ──────
    t1 = pd.read_csv(TABLE1, index_col=0).loc[SCALE_ORDER]
    max_diff = (df["mean_char_count"] - t1["char_count_mean"]).abs().max()
    print(f"Cross-check: item_features char_count vs table1_basic_stats.csv "
          f"mean chars -> max |diff| = {max_diff:.4f} (identical convention)")

    # ── equal-weight CABI ─────────────────────────────────────────────────
    df["cabi"] = compute_cabi(df, EQUAL_WEIGHTS)
    df["rank"] = df["cabi"].rank(ascending=False).astype(int)

    # ── sensitivity intervals ─────────────────────────────────────────────
    sens = sensitivity_intervals(df)
    df["cabi_min"], df["cabi_max"] = sens.min(axis=1), sens.max(axis=1)

    # ── PCA / entropy weights ─────────────────────────────────────────────
    X = df[DIMS].values
    w_pca, var_ratio = pca_weights(X)
    w_ent, E = entropy_weights(X)
    df["cabi_pca"] = compute_cabi(df, w_pca)
    df["cabi_entropy"] = compute_cabi(df, w_ent)
    df["rank_pca"] = df["cabi_pca"].rank(ascending=False).astype(int)
    df["rank_entropy"] = df["cabi_entropy"].rank(ascending=False).astype(int)

    # ── full table (sorted by equal-weight rank) ──────────────────────────
    out = df.sort_values("rank")
    print("\n" + "=" * 74)
    print("CABI ranking, per-item reading time (equal weights 0.25)")
    print("=" * 74)
    cols = ["rank", "cabi", "cabi_min", "cabi_max",
            "norm_reading_time", "norm_readability", "norm_abstraction", "norm_mismatch"]
    print(out[cols].round(4).to_string())

    # ── weight vectors ────────────────────────────────────────────────────
    print("\n── Weight vectors (equal / PCA / entropy) ──")
    print(f"{'dimension':<14}{'equal':>9}{'PCA':>9}{'entropy':>9}")
    for i, d in enumerate(DIM_LABELS):
        print(f"{d:<14}{EQUAL_WEIGHTS[i]:>9.4f}{w_pca[i]:>9.4f}{w_ent[i]:>9.4f}")
    print(f"PC1 explained variance ratio : {var_ratio[0]:.4f}")

    # ── DASS-42 / ASRS overlap (honest reporting) ─────────────────────────
    print("\n" + "=" * 74)
    print("Honest reporting: DASS-42 (#2) vs ASRS (#3) boundary")
    print("=" * 74)
    for a, b in [("DASS-42", "ASRS")]:
        gap = df.loc[a, "cabi"] - df.loc[b, "cabi"]
        lo_a, hi_a = df.loc[a, "cabi_min"], df.loc[a, "cabi_max"]
        lo_b, hi_b = df.loc[b, "cabi_min"], df.loc[b, "cabi_max"]
        overlap = not (lo_a > hi_b or lo_b > hi_a)
        print(f"  DASS-42 CABI = {df.loc[a,'cabi']:.4f} [{lo_a:.4f}, {hi_a:.4f}]")
        print(f"  ASRS    CABI = {df.loc[b,'cabi']:.4f} [{lo_b:.4f}, {hi_b:.4f}]")
        print(f"  point gap            = {gap:.4f}")
        if overlap:
            lo_ov = max(lo_a, lo_b)
            hi_ov = min(hi_a, hi_b)
            print(f"  sensitivity overlap  = YES, in [{lo_ov:.4f}, {hi_ov:.4f}] "
                  f"(width {hi_ov - lo_ov:.4f})")
            print("  => at some +/-20% perturbations ASRS can outrank DASS-42;")
            print("     report them as a tied/adjacent high-burden pair, not a")
            print("     strictly ordered #2 / #3.")
        else:
            print(f"  sensitivity overlap  = NO (separated)")
    print("  NOTE: the +/-20% interval is a local sensitivity range, not a")
    print("  confidence interval; overlap does not establish statistical tie.")

    # ── three-scheme comparison ───────────────────────────────────────────
    print("\n" + "=" * 74)
    print("Ranking under equal / PCA / entropy weights")
    print("=" * 74)
    cmp = out[["cabi", "rank", "cabi_pca", "rank_pca",
               "cabi_entropy", "rank_entropy"]].round(4)
    print(cmp.to_string())
    col = {"equal": "cabi", "pca": "cabi_pca", "entropy": "cabi_entropy"}
    for a, b in [("equal", "pca"), ("equal", "entropy"), ("pca", "entropy")]:
        r, p = stats.spearmanr(out[col[a]], out[col[b]])
        print(f"  Spearman {a} vs {b}: rho = {r:.4f}  (p = {p:.4f})")

    # ── save ──────────────────────────────────────────────────────────────
    save = out[["rank", "cabi", "cabi_min", "cabi_max", *DIMS,
                "cabi_pca", "rank_pca", "cabi_entropy", "rank_entropy",
                "mean_char_count", "reading_time_sec_per_item", "n_items"]].copy()
    save.index.name = "instrument"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save.round(4).to_csv(OUT, encoding="utf-8-sig")
    print(f"\nSaved: {OUT}")

    print("\n" + "#" * 74)
    print("Phase 11 complete.")


if __name__ == "__main__":
    main()
