"""
Revision task 2: separate text-based from respondent-adjusted CABI.

R4 point 5: the respondent-risk factor (self-report 1.0, parent/teacher-rated
0.5) is a heuristic that feeds straight into the mismatch dimension and hence
into the ranking. The reviewer asked for the two scores to be reported
separately and for a wider sensitivity analysis.

  2.1  CABI_text     — mismatch = raw vocabulary difficulty, no risk factor
                       applied (equivalent to risk = 1.0 for every instrument).
                       A pure text-property index.
  2.2  CABI_adjusted — the task-1 per-item index, risk factor 0.5 for the two
                       proxy-rated instruments (SNAP-IV, WFIRS-P).
  2.3  Full sweep of the proxy risk factor from 0.50 to 1.00 in steps of 0.05,
       recording the complete eight-instrument ranking at every step.

Baseline risk factor is 0.5 throughout (the published pipeline value; the
manuscript text saying 0.7 is a text error).

Outputs:
  results/tables/revision/table_cabi_text_vs_adjusted.csv
  results/tables/revision/table_risk_factor_sweep.csv
  results/figures/revision/fig_risk_factor_sweep.pdf (+ .png)
"""

import sys
import functools
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.revision_common import (
    SCALE_ORDER, REV_TABLES, REV_FIGS, PROXY_RISK_FACTOR,
    build_item_level, build_scale_level, compute_cabi,
)

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]
matplotlib.rcParams["axes.unicode_minus"] = False

SCALE_COLORS = {
    "GAD-7": "#E41A1C", "PHQ-9": "#377EB8", "ASRS": "#4DAF4A", "PSQI": "#984EA3",
    "SNAP-IV": "#FF7F00", "DASS-42": "#A65628", "WFIRS-P": "#F781BF", "SCL-90": "#666666",
}
PROXY_SCALES = ["SNAP-IV", "WFIRS-P"]
SWEEP = np.round(np.arange(0.50, 1.001, 0.05), 2)


def cabi_at_risk(item_df, r):
    """CABI with the proxy-rated instruments discounted by factor r."""
    d = item_df.copy()
    d["mismatch_r"] = d["vocab_difficulty"] * np.where(d["risk_factor"] < 1.0, r, 1.0)
    s = build_scale_level(d, char_col="char_cjk", mismatch_col="mismatch_r")
    return compute_cabi(s), s


def main():
    print("Revision task 2: text-based vs respondent-adjusted CABI")
    print("#" * 76)
    REV_TABLES.mkdir(parents=True, exist_ok=True)

    item_df = build_item_level()
    proxy_items = item_df[item_df["risk_factor"] < 1.0]
    print(f"Proxy-rated instruments: {sorted(proxy_items['scale'].unique())} "
          f"({len(proxy_items)} items)")
    print(f"Baseline proxy risk factor: {PROXY_RISK_FACTOR}\n")

    # ── 2.1 / 2.2 ────────────────────────────────────────────────────────
    print("=" * 76)
    print("2.1 / 2.2  CABI_text (no risk factor)  vs  CABI_adjusted (risk 0.5)")
    print("=" * 76)

    cabi_text, s_text = cabi_at_risk(item_df, 1.0)
    cabi_adj, s_adj = cabi_at_risk(item_df, PROXY_RISK_FACTOR)

    out = pd.DataFrame({
        "respondent_type": np.where(s_adj.index.isin(PROXY_SCALES),
                                    "proxy (parent/teacher)", "self-report"),
        "norm_mismatch_text": s_text["norm_mismatch"],
        "norm_mismatch_adjusted": s_adj["norm_mismatch"],
        "CABI_text": cabi_text,
        "CABI_adjusted": cabi_adj,
    })
    out["rank_text"] = out["CABI_text"].rank(ascending=False).astype(int)
    out["rank_adjusted"] = out["CABI_adjusted"].rank(ascending=False).astype(int)
    out["rank_shift"] = out["rank_text"] - out["rank_adjusted"]
    out["cabi_delta"] = out["CABI_adjusted"] - out["CABI_text"]
    out = out.sort_values("rank_adjusted")

    print(out.round(4).to_string())
    rho, p = stats.spearmanr(out["CABI_text"], out["CABI_adjusted"])
    moved = out[out["rank_shift"] != 0]
    print(f"\n  Spearman rho (text vs adjusted) = {rho:.4f}  (p = {p:.4f})")
    print(f"  Instruments changing rank: {len(moved)}/8"
          + ("" if len(moved) == 0 else f"  -> {list(moved.index)}"))
    print("  Note: applying the risk factor renormalises the mismatch dimension,")
    print("  so self-report instruments shift slightly even though only the two")
    print("  proxy instruments are discounted.")
    out.round(4).to_csv(REV_TABLES / "table_cabi_text_vs_adjusted.csv",
                        encoding="utf-8-sig")
    print(f"  Saved: {REV_TABLES / 'table_cabi_text_vs_adjusted.csv'}")

    # ── 2.3 sweep ────────────────────────────────────────────────────────
    print("\n" + "=" * 76)
    print(f"2.3  Proxy risk factor sweep {SWEEP[0]:.2f} -> {SWEEP[-1]:.2f} (step 0.05)")
    print("=" * 76)

    rows = []
    for r in SWEEP:
        c, _ = cabi_at_risk(item_df, float(r))
        rk = c.rank(ascending=False).astype(int)
        for sc in SCALE_ORDER:
            rows.append({"risk_factor": float(r), "scale": sc,
                         "cabi": float(c[sc]), "rank": int(rk[sc])})
    sweep = pd.DataFrame(rows)
    sweep.round(4).to_csv(REV_TABLES / "table_risk_factor_sweep.csv",
                          index=False, encoding="utf-8-sig")

    piv_c = sweep.pivot(index="risk_factor", columns="scale", values="cabi")[SCALE_ORDER]
    piv_r = sweep.pivot(index="risk_factor", columns="scale", values="rank")[SCALE_ORDER]

    print("\n  CABI by risk factor:")
    print("  " + piv_c.round(4).to_string().replace("\n", "\n  "))
    print("\n  Rank by risk factor:")
    print("  " + piv_r.to_string().replace("\n", "\n  "))

    print("\n  ── Which ranks move over the full 0.50-1.00 interval? ──")
    stable, unstable = [], []
    for sc in SCALE_ORDER:
        u = sorted(int(x) for x in piv_r[sc].unique())
        (stable if len(u) == 1 else unstable).append((sc, u))
    for sc, u in sorted(stable, key=lambda x: x[1][0]):
        print(f"    {sc:<9} rank {u[0]}  — UNCHANGED across the whole interval")
    for sc, u in sorted(unstable, key=lambda x: min(x[1])):
        sub = piv_r[sc]
        switches = [(float(piv_r.index[i]), int(sub.iloc[i - 1]), int(sub.iloc[i]))
                    for i in range(1, len(sub)) if sub.iloc[i] != sub.iloc[i - 1]]
        detail = ", ".join(f"#{a}->#{b} at r={x:.2f}" for x, a, b in switches)
        print(f"    {sc:<9} ranks {u}  — changes: {detail}")

    phq_ranks = sorted(piv_r["PHQ-9"].unique())
    print(f"\n  PHQ-9 rank across the entire sweep: {phq_ranks}  "
          f"-> {'STAYS #1 THROUGHOUT' if phq_ranks == [1] else 'DOES NOT stay #1'}")
    print(f"  Saved: {REV_TABLES / 'table_risk_factor_sweep.csv'}")

    # ── figure ───────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for sc in SCALE_ORDER:
        ax.plot(piv_c.index, piv_c[sc], "-o", ms=4, lw=1.9,
                color=SCALE_COLORS[sc], label=sc)
        ax.text(piv_c.index[-1] + 0.006, piv_c[sc].iloc[-1], sc, fontsize=8.5,
                color=SCALE_COLORS[sc], va="center", fontweight="bold")
    ax.axvline(PROXY_RISK_FACTOR, color="#333333", ls="--", lw=1.2)
    ax.text(PROXY_RISK_FACTOR + 0.006, ax.get_ylim()[1] * 0.98,
            f"published baseline\nr = {PROXY_RISK_FACTOR}", fontsize=8.5,
            va="top", color="#333333")
    ax.set_xlabel("Proxy-rated risk factor applied to SNAP-IV and WFIRS-P", fontsize=11)
    ax.set_ylabel("CABI (per-item corrected)", fontsize=11)
    ax.set_xlim(0.47, 1.06)
    ax.set_title("CABI sensitivity to the respondent-risk heuristic",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, ncol=2, loc="center left")
    REV_FIGS.mkdir(parents=True, exist_ok=True)
    p = REV_FIGS / "fig_risk_factor_sweep.pdf"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    fig.savefig(p.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p.name} (+ .png)")

    print("\n" + "#" * 76)
    print("Task 2 complete.")


if __name__ == "__main__":
    main()
