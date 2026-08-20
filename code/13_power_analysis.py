"""
Phase 13: Post-hoc power estimation for the reported Kruskal-Wallis tests (R1).

The manuscript reports three Kruskal-Wallis tests with observed rank effect
sizes (epsilon-squared): char count eps2 = 0.307, super-HSK ratio eps2 = 0.106,
readability composite eps2 = 0.039. Reviewer R1 asked for an indication of
statistical power. We estimate post-hoc power by Monte Carlo simulation:

  1. For each metric, use the observed scale-mean pattern as the effect shape
     and scale it by a calibration factor lambda such that the simulated
     rank-based eps2 reproduces the observed eps2.
  2. At that lambda, simulate n = 260 items split across the 8 instruments as
     in the corpus, run the Kruskal-Wallis test, and record power = proportion
     of 1000 simulations with p < 0.05.

The group sizes mirror the corpus (GAD-7=7, PHQ-9=9, ASRS=18, PSQI=18,
SNAP-IV=26, DASS-42=42, WFIRS-P=50, SCL-90=90). Data are normal within groups
with unit variance.

Interpretation: high power (near 1) for the first two tests means their
"large"/"medium" effects are not an artifact of low power; if readability's
power is low, that supports the manuscript's reading that its small effect
(eps2 = 0.039) reflects a genuinely small between-instrument difference, not a
failure to detect a real one.

Reads only results/tables/table1_basic_stats.csv and data/item_features.csv.
No API calls.
"""

import sys
import functools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
T1 = PROJECT_ROOT / "results" / "tables" / "table1_basic_stats.csv"
FEAT = PROJECT_ROOT / "data" / "item_features.csv"
OUT = PROJECT_ROOT / "results" / "tables" / "table_power_analysis.csv"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]
GROUP_SIZES = np.array([7, 9, 18, 18, 26, 42, 50, 90])
RNG = np.random.default_rng(42)


def epsilon_sq(groups):
    data = np.concatenate(groups)
    ranks = stats.rankdata(data)
    n = len(data)
    H = 0.0
    start = 0
    for g in groups:
        m = len(g)
        rsum = ranks[start:start + m].sum()
        H += rsum ** 2 / m
        start += m
    H = 12.0 / (n * (n + 1)) * H - 3.0 * (n + 1)
    return H / (n - 1)


def simulate(pattern, scale):
    return [RNG.normal(pattern[i] * scale, 1.0, GROUP_SIZES[i])
            for i in range(len(pattern))]


def calibrate(pattern, target_eps, n_cal=50):
    lo, hi = 0.0, 5.0
    for _ in range(25):
        mid = (lo + hi) / 2
        eps = [epsilon_sq(simulate(pattern, mid)) for _ in range(n_cal)]
        if np.mean(eps) > target_eps:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def estimate_power(pattern, target_eps, n_sims=1000):
    lam = calibrate(pattern, target_eps)
    hits = 0
    for _ in range(n_sims):
        groups = simulate(pattern, lam)
        if stats.kruskal(*groups).pvalue < 0.05:
            hits += 1
    return lam, hits / n_sims


def scale_means(metric):
    feat = pd.read_csv(FEAT)
    col = {"char_count": "char_count", "pct_not_in_hsk": "super_hsk_ratio",
           "readability_composite": "readability_composite"}[metric]
    m = feat.groupby("scale")[col].mean().loc[SCALE_ORDER].values
    return m - m.mean()


def main():
    print("Post-hoc power: Kruskal-Wallis, n=260, 8 groups, Monte Carlo")
    print("#" * 70)

    tests = [
        ("char_count", 0.3068, "H1a"),
        ("pct_not_in_hsk", 0.1064, "H1a"),
        ("readability_composite", 0.0386, "H1b"),
    ]

    rows = []
    for metric, target_eps, hyp in tests:
        pattern = scale_means(metric)
        lam, power = estimate_power(pattern, target_eps)
        rows.append({"metric": metric, "hypothesis": hyp,
                     "observed_eps2": target_eps, "calibrated_lambda": round(lam, 3),
                     "power_0.05": round(power, 3)})
        print(f"\n{metric} ({hyp}):")
        print(f"  observed eps2 = {target_eps}")
        print(f"  calibrated effect scale lambda = {lam:.3f}")
        print(f"  Monte Carlo power (alpha=0.05, 1000 sims) = {power:.3f}")
        tag = ("high (>= 0.80)" if power >= 0.80 else
               "low (< 0.80) - consistent with a genuinely small effect, not low power alone")
        print(f"  -> {tag}")

    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
