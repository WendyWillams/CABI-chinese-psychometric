"""
Revision task 1: per-item CABI correction + Total Burden Index.

R4 point 1: CABI is presented as a per-item cognitive-density index, but its
reading_time dimension used each instrument's TOTAL reading time. That makes
25% of the index a length-of-instrument quantity pointing the opposite way
from the other three dimensions (SCL-90 scored 1.00 on reading_time while
having the SHORTEST items in the set, 2.70 s each).

This script:
  1.3 recomputes CABI with a per-item reading_time dimension (CABI_peritem)
  1.4 builds a separate Total Burden Index  TBI = n_items x CABI_peritem
  1.5 quantifies the CABI/TBI dissociation (Spearman rho + slope chart)
  1.6 reruns every downstream analysis on the corrected index
  1.7 checks whether the DASS-42 / ASRS gap survives +/-20% weight perturbation

It also audits the published table_cabi_final.csv row by row, verifying that
the mean of the four normalised dimensions equals the reported CABI.

Character convention: Chinese characters only (see 20_charcount_convention.py).

Outputs -> results/tables/revision/ and results/figures/revision/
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.revision_common import (
    SCALE_ORDER, TABLES, REV_TABLES, REV_FIGS, EQUAL_WEIGHTS, DIMENSIONS,
    build_item_level, build_scale_level, compute_cabi, minmax,
)

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]
matplotlib.rcParams["axes.unicode_minus"] = False

SCALE_COLORS = {
    "GAD-7": "#E41A1C", "PHQ-9": "#377EB8", "ASRS": "#4DAF4A", "PSQI": "#984EA3",
    "SNAP-IV": "#FF7F00", "DASS-42": "#A65628", "WFIRS-P": "#F781BF", "SCL-90": "#666666",
}
NORM_DIMS = ["norm_reading_time", "norm_readability", "norm_abstraction", "norm_mismatch"]


def save_fig(fig, stem):
    REV_FIGS.mkdir(parents=True, exist_ok=True)
    p = REV_FIGS / f"{stem}.pdf"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    fig.savefig(p.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {p.name} (+ .png)")


# ─────────────────────────────────────────────────────────────────────────
def audit_published_table5():
    """Verify mean(4 normalised dims) == reported CABI for each published row."""
    print("=" * 74)
    print("AUDIT  Published table_cabi_final.csv: mean(4 dims) == CABI ?")
    print("=" * 74)
    t = pd.read_csv(TABLES / "table_cabi_final.csv", encoding="utf-8-sig", index_col=0)
    t["recomputed"] = t[NORM_DIMS].mean(axis=1)
    t["delta"] = (t["recomputed"] - t["cabi"]).abs()
    t["consistent"] = t["delta"] < 5e-4
    print(t[NORM_DIMS + ["cabi", "recomputed", "delta", "consistent"]].round(5).to_string())
    bad = t[~t["consistent"]]
    print(f"\n  Inconsistent rows: {len(bad)}/8"
          + ("" if len(bad) == 0 else f"  -> {list(bad.index)}"))
    p = REV_TABLES / "table_published_table5_audit.csv"
    t.round(5).to_csv(p, encoding="utf-8-sig")
    print(f"  Saved: {p}")
    return t


# ─────────────────────────────────────────────────────────────────────────
def sensitivity(scale_df, weights=None):
    """+/-20% on one weight at a time, renormalised; interval = min/max."""
    w0 = weights or EQUAL_WEIGHTS
    res = {"baseline": compute_cabi(scale_df, w0)}
    for comp in DIMENSIONS:
        for delta, tag in [(1.2, "+20%"), (0.8, "-20%")]:
            w = dict(w0)
            w[comp] = w0[comp] * delta
            tot = sum(w.values())
            w = {k: v / tot for k, v in w.items()}
            res[f"{comp}_{tag}"] = compute_cabi(scale_df, w)
    s = pd.DataFrame(res)
    pert = s.drop(columns=["baseline"])
    s["cabi_min"] = pert.min(axis=1)
    s["cabi_max"] = pert.max(axis=1)
    return s


def derive_tiers(s):
    """Group instruments into tiers by chaining overlapping +/-20% intervals.

    A strict total order is not defensible when adjacent perturbation intervals
    overlap, so instruments are reported in tiers instead. Tiers are the
    connected components of the 'adjacent intervals overlap' relation, walking
    down the CABI ranking.
    """
    order = s.sort_values("CABI_peritem", ascending=False).index.tolist()
    tiers, cur, k = {}, [order[0]], 1
    for a, b in zip(order[:-1], order[1:]):
        overlap = not (s.loc[a, "cabi_min"] > s.loc[b, "cabi_max"]
                       or s.loc[b, "cabi_min"] > s.loc[a, "cabi_max"])
        if overlap:
            cur.append(b)
        else:
            tiers[k] = cur
            k += 1
            cur = [b]
    tiers[k] = cur
    return tiers


def pca_weights(X):
    pca = PCA(n_components=min(X.shape))
    pca.fit(X)
    load = pca.components_[0]
    w = load ** 2
    return w / w.sum(), pca.explained_variance_ratio_, load


def entropy_weights(X):
    Xp = X.copy()
    Xp[Xp <= 0] = 1e-10
    P = Xp / Xp.sum(axis=0, keepdims=True)
    k = 1.0 / np.log(X.shape[0])
    E = -k * np.sum(P * np.log(P + 1e-30), axis=0)
    D = 1.0 - E
    return D / D.sum(), E


# ─────────────────────────────────────────────────────────────────────────
def main():
    print("Revision task 1: per-item CABI + Total Burden Index")
    print("#" * 74)
    REV_TABLES.mkdir(parents=True, exist_ok=True)

    audit_published_table5()

    item_df = build_item_level()
    s = build_scale_level(item_df, char_col="char_cjk")
    s["CABI_peritem"] = compute_cabi(s)

    # ── 1.3 corrected CABI ────────────────────────────────────────────────
    print("\n" + "=" * 74)
    print("1.3  CABI_peritem (equal weights, Chinese-character convention)")
    print("=" * 74)
    rank = s.sort_values("CABI_peritem", ascending=False).copy()
    rank["rank_cabi"] = range(1, 9)
    print(rank[NORM_DIMS + ["CABI_peritem", "rank_cabi"]].round(4).to_string())

    # ── 1.4 Total Burden Index ────────────────────────────────────────────
    print("\n" + "=" * 74)
    print("1.4  Total Burden Index  TBI = n_items x CABI_peritem")
    print("=" * 74)
    s["TBI_raw"] = s["n_items"] * s["CABI_peritem"]
    s["TBI"] = minmax(s["TBI_raw"])
    tb = s.sort_values("TBI", ascending=False)[
        ["n_items", "CABI_peritem", "TBI_raw", "TBI", "total_reading_time_min"]]
    print(tb.round(4).to_string())

    # ── 1.5 dissociation ──────────────────────────────────────────────────
    print("\n" + "=" * 74)
    print("1.5  CABI_peritem vs TBI dissociation")
    print("=" * 74)
    s["rank_cabi"] = s["CABI_peritem"].rank(ascending=False).astype(int)
    s["rank_tbi"] = s["TBI"].rank(ascending=False).astype(int)
    s["rank_shift"] = s["rank_cabi"] - s["rank_tbi"]
    rho, p_rho = stats.spearmanr(s["CABI_peritem"], s["TBI"])
    cmp = s.sort_values("rank_cabi")[
        ["n_items", "CABI_peritem", "rank_cabi", "TBI", "rank_tbi", "rank_shift",
         "TBI_raw", "total_reading_time_min"]]
    print(cmp.round(4).to_string())
    print(f"\n  Spearman rho (CABI_peritem vs TBI) = {rho:.4f}  (p = {p_rho:.4f})")
    print("  INTERPRETATION: low rank correlation, not statistically distinguishable")
    print("  from zero, with minimal power at n=8. This is NOT evidence of")
    print("  independence or orthogonality. The substantive claim rests on the")
    print("  specific rank displacements below, which are exact facts about the")
    print("  eight instruments and require no inferential statistics.")
    print("  Largest rank shifts:")
    top = s.reindex(s["rank_shift"].abs().sort_values(ascending=False).index)
    for i in top.index[:3]:
        print(f"    {i:<9} CABI #{int(s.loc[i,'rank_cabi'])} -> TBI #{int(s.loc[i,'rank_tbi'])}"
              f"  ({int(s.loc[i,'rank_shift']):+d})")
    cmp.round(4).to_csv(REV_TABLES / "table_cabi_vs_tbi.csv", encoding="utf-8-sig")
    print(f"  Saved: {REV_TABLES / 'table_cabi_vs_tbi.csv'}")

    # slope chart
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for sc in SCALE_ORDER:
        y1, y2 = s.loc[sc, "rank_cabi"], s.loc[sc, "rank_tbi"]
        ax.plot([0, 1], [y1, y2], "-o", color=SCALE_COLORS[sc], lw=2, ms=7)
        ax.text(-0.04, y1, f"{sc}", ha="right", va="center", fontsize=9,
                color=SCALE_COLORS[sc], fontweight="bold")
        ax.text(1.04, y2, f"{sc}", ha="left", va="center", fontsize=9,
                color=SCALE_COLORS[sc], fontweight="bold")
    ax.set_xlim(-0.45, 1.45); ax.set_ylim(8.6, 0.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["CABI\n(per-item density)", "TBI\n(total burden)"], fontsize=11)
    ax.set_ylabel("Rank (1 = highest)", fontsize=11)
    ax.set_yticks(range(1, 9))
    ax.set_title("Dissociation between per-item cognitive density and total burden",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "fig_cabi_vs_tbi_slope")

    # ── 1.6 downstream reruns ─────────────────────────────────────────────
    print("\n" + "=" * 74)
    print("1.6  Downstream analyses recomputed on CABI_peritem")
    print("=" * 74)

    # (a) +/-20% sensitivity
    sens = sensitivity(s)
    s["cabi_min"], s["cabi_max"] = sens["cabi_min"], sens["cabi_max"]
    print("\n  (a) +/-20% weight sensitivity:")
    for sc in s.sort_values("CABI_peritem", ascending=False).index:
        print(f"    {int(s.loc[sc,'rank_cabi'])}. {sc:<9} {s.loc[sc,'CABI_peritem']:.4f}  "
              f"[{s.loc[sc,'cabi_min']:.4f}, {s.loc[sc,'cabi_max']:.4f}]")

    # (b) PCA / entropy weights on the NEW 4-dim matrix
    X = s.loc[SCALE_ORDER, NORM_DIMS].values
    w_pca, var_ratio, load = pca_weights(X)
    w_ent, E = entropy_weights(X)
    print("\n  (b) Weight vectors on the corrected matrix:")
    print(f"    {'dimension':<14}{'equal':>9}{'PCA':>9}{'entropy':>9}")
    for i, d in enumerate(DIMENSIONS):
        print(f"    {d:<14}{0.25:>9.4f}{w_pca[i]:>9.4f}{w_ent[i]:>9.4f}")
    print(f"    PC1 explained variance : {var_ratio[0]:.4f}")
    print(f"    PC1 raw loadings       : {np.round(load, 4).tolist()}")
    print(f"    NOTE: PC1 explains only {var_ratio[0]:.1%} of variance across four")
    print("    dimensions, so it does not represent a dominant latent structure.")
    print("    PCA weighting is reported as a SENSITIVITY CHECK ONLY, not as an")
    print("    alternative primary specification. Entropy weighting is the")
    print("    primary robustness evidence.")

    wdf = s.loc[SCALE_ORDER, NORM_DIMS].copy()
    wdf["cabi_equal"] = s["CABI_peritem"]
    wdf["cabi_pca"] = X @ w_pca
    wdf["cabi_entropy"] = X @ w_ent
    for c in ["equal", "pca", "entropy"]:
        wdf[f"rank_{c}"] = wdf[f"cabi_{c}"].rank(ascending=False).astype(int)
    wdf["pc1_explained_variance"] = var_ratio[0]
    wdf["pca_role"] = "sensitivity check only, not an alternative primary specification"
    wdf = wdf.sort_values("rank_equal")
    print("\n  Ranking under three weighting schemes:")
    print(wdf[["cabi_equal", "rank_equal", "cabi_pca", "rank_pca",
               "cabi_entropy", "rank_entropy"]].round(4).to_string())
    for a, b in [("equal", "pca"), ("equal", "entropy"), ("pca", "entropy")]:
        r, _ = stats.spearmanr(wdf[f"cabi_{a}"], wdf[f"cabi_{b}"])
        print(f"    Spearman {a} vs {b}: rho = {r:.4f}")
    wdf.round(4).to_csv(REV_TABLES / "table_weight_robustness_peritem.csv",
                        encoding="utf-8-sig")

    # (c) item-level 4-dim correlation matrix
    print("\n  (c) Item-level 4-dimension correlation (Pearson):")
    idf = item_df.copy()
    idf["reading_time"] = idf["char_cjk"]
    sub = idf[["reading_time", "readability_composite", "abstraction", "mismatch_raw"]].dropna()
    sub.columns = DIMENSIONS
    corr = sub.corr()
    print("    " + corr.round(3).to_string().replace("\n", "\n    "))
    off = corr.where(~np.eye(4, dtype=bool)).abs()
    print(f"    n used = {len(sub)}  |  max |r| off-diagonal = {off.max().max():.3f} "
          f"({off.stack().idxmax()[0]} & {off.stack().idxmax()[1]})")
    print("    Reported as limited pairwise correlation / no evidence of problematic")
    print("    collinearity. NOT a claim of statistical independence.")
    corr.round(4).to_csv(REV_TABLES / "table_dim_correlation_peritem.csv",
                         encoding="utf-8-sig")

    # (d) radar
    ang = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist(); ang += ang[:1]
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for sc in SCALE_ORDER:
        v = s.loc[sc, NORM_DIMS].tolist(); v += v[:1]
        ax.plot(ang, v, lw=2, label=sc, color=SCALE_COLORS[sc])
        ax.fill(ang, v, alpha=0.07, color=SCALE_COLORS[sc])
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(["Reading time\n(per item)", "Readability", "Abstraction", "Mismatch"],
                       fontsize=10)
    ax.set_ylim(0, 1); ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("CABI component profile (per-item corrected)", fontsize=12,
                 fontweight="bold", pad=26)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.10), fontsize=9)
    save_fig(fig, "fig_cabi_peritem_radar")

    # (e) sensitivity bar chart, grouped into tiers
    tiers = derive_tiers(s)
    print("\n  (e) Tiers (connected components of overlapping +/-20% intervals):")
    for k, members in tiers.items():
        lo = min(s.loc[m, "cabi_min"] for m in members)
        hi = max(s.loc[m, "cabi_max"] for m in members)
        print(f"    Tier {k}: {', '.join(members)}   span [{lo:.4f}, {hi:.4f}]")
    tier_of = {m: k for k, ms in tiers.items() for m in ms}
    s["tier"] = pd.Series(tier_of)

    order = s.sort_values("CABI_peritem").index.tolist()
    base = s.loc[order, "CABI_peritem"]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    y = np.arange(len(order))

    # shaded band per tier, drawn behind the bars
    band = {1: "#F2F2F2", 2: "#E8E8E8", 3: "#F2F2F2", 4: "#E8E8E8"}
    for k, members in tiers.items():
        idx = [order.index(m) for m in members]
        ax.axhspan(min(idx) - 0.5, max(idx) + 0.5, color=band[k], zorder=0)
        ax.text(0.985, max(idx), f"Tier {k}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9, color="#555555",
                style="italic", zorder=5)
        if min(idx) > 0:
            ax.axhline(min(idx) - 0.5, color="#999999", lw=1.0, ls="--", zorder=1)

    ax.barh(y, base, color=[SCALE_COLORS[i] for i in order], alpha=0.88,
            height=0.55, zorder=3)
    ax.errorbar(base, y,
                xerr=[base - s.loc[order, "cabi_min"], s.loc[order, "cabi_max"] - base],
                fmt="none", ecolor="#333333", capsize=4, elinewidth=1.4, zorder=4,
                label="+/-20% weight perturbation")
    for i, sc in enumerate(order):
        ax.text(base[sc] + 0.014, i, f"{base[sc]:.3f}", va="center", fontsize=9, zorder=5)
    ax.set_yticks(y); ax.set_yticklabels(order)
    ax.set_xlabel("CABI (per-item corrected)", fontsize=11)
    ax.set_xlim(0, 1.02); ax.set_ylim(-0.5, len(order) - 0.5)
    ax.set_title("CABI tiers with +/-20% weight sensitivity (per-item corrected)\n"
                 "Tiers group instruments whose perturbation intervals overlap",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    save_fig(fig, "fig_cabi_peritem_tiers")

    # (f) version evolution table
    print("\n  (f) Version evolution:")
    v1 = pd.read_csv(TABLES / "table5_cabi_ranking.csv", encoding="utf-8-sig")
    v1 = v1[["scale", "cabi", "rank"]].rename(columns={"cabi": "v1_bert_cabi",
                                                       "rank": "v1_bert_rank"})
    pub = pd.read_csv(TABLES / "table_cabi_final.csv", encoding="utf-8-sig")
    pub = pub[["scale", "cabi", "rank"]].rename(
        columns={"cabi": "published_total_cabi", "rank": "published_total_rank"})
    new = s.reset_index()[["scale", "CABI_peritem", "rank_cabi"]].rename(
        columns={"CABI_peritem": "final_peritem_cabi", "rank_cabi": "final_peritem_rank"})
    ev = v1.merge(pub, on="scale").merge(new, on="scale")
    ev["rank_shift_published_to_final"] = ev["published_total_rank"] - ev["final_peritem_rank"]
    ev = ev.sort_values("final_peritem_rank")
    print("    " + ev.round(4).to_string(index=False).replace("\n", "\n    "))
    ev.round(4).to_csv(REV_TABLES / "table_version_evolution.csv",
                       index=False, encoding="utf-8-sig")

    # ── 1.7 DASS-42 vs ASRS overlap ───────────────────────────────────────
    print("\n" + "=" * 74)
    print("1.7  Adjacent-rank overlap under +/-20% perturbation")
    print("=" * 74)
    ordr = s.sort_values("CABI_peritem", ascending=False).index.tolist()
    for a, b in zip(ordr[:-1], ordr[1:]):
        lo_a, hi_a = s.loc[a, "cabi_min"], s.loc[a, "cabi_max"]
        lo_b, hi_b = s.loc[b, "cabi_min"], s.loc[b, "cabi_max"]
        ov = not (lo_a > hi_b or lo_b > hi_a)
        gap = s.loc[a, "CABI_peritem"] - s.loc[b, "CABI_peritem"]
        print(f"  #{int(s.loc[a,'rank_cabi'])} {a:<9} [{lo_a:.4f}, {hi_a:.4f}]  vs  "
              f"#{int(s.loc[b,'rank_cabi'])} {b:<9} [{lo_b:.4f}, {hi_b:.4f}]   "
              f"gap={gap:.4f}  {'OVERLAP' if ov else 'separated'}")

    s.round(4).to_csv(REV_TABLES / "table_cabi_peritem_final.csv", encoding="utf-8-sig")
    print(f"\n  Saved: {REV_TABLES / 'table_cabi_peritem_final.csv'}")
    print("\n" + "#" * 74)
    print("Task 1 complete.")


if __name__ == "__main__":
    main()
