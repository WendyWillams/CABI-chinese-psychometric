"""
R4-#1 fix: reading_time must be PER-ITEM cognitive density, not instrument
total reading time.

BUG (published pipeline, code/06_cabi_index.py):
    norm_reading_time = minmax( scale-level TOTAL_reading_time )
  -> SCL-90 (90 items) scored 1.00 on this dimension despite having the
     SHORTEST items in the corpus. One quarter of CABI silently became an
     instrument-length penalty, contradicting the stated per-item-density
     definition.

FIX (R4 point 1):
  1. item_rt       = 0.30 * char_count          # per-item reading time
  2. norm_rt_item  = minmax(item_rt) over 260   # item-level density, [0,1]
  3. reading_time[scale] = mean(norm_rt_item)   # scale score = mean item density

The other three dimensions (readability, abstraction, mismatch) are the
scale-level min-max normalised means of the corresponding item_features.csv
columns — the same convention as the published pipeline. The spec allowed a
hardcoded dict; the script prints that dict (computed from the real data) so
it can be pasted in place if you prefer to freeze the values.

Output:
  console: old-vs-new reading_time dimension, corrected CABI ranking
  results/tables/revision/table_cabi_reading_time_fix.csv
"""

import sys
import functools
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV = PROJECT_ROOT / "data" / "item_features.csv"
OUT = PROJECT_ROOT / "results" / "tables" / "revision" / "table_cabi_reading_time_fix.csv"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]
READING_SPEED_SEC_PER_CHAR = 0.30
WEIGHTS = {"reading_time": 0.25, "readability": 0.25, "abstraction": 0.25, "mismatch": 0.25}
OTHER_DIMS = ["readability", "abstraction", "mismatch"]
# item_features.csv column backing each dimension
DIM_COLUMN = {"readability": "readability_composite",
              "abstraction": "abstraction",
              "mismatch": "mismatch"}


def minmax(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0.0


def main():
    print("R4-#1 fix: per-item reading_time dimension")
    print("#" * 74)

    df = pd.read_csv(CSV)
    scale_col = "scale" if "scale" in df.columns else "instrument"
    if "char_count" not in df.columns:
        raise SystemExit(f"item_features.csv lacks a char_count column: {list(df.columns)}")

    n_items = len(df)
    print(f"Loaded {n_items} items from {df[scale_col].nunique()} instruments "
          f"(grouping column: '{scale_col}')\n")

    # ── 1. per-item reading time ──────────────────────────────────────────
    df["item_rt"] = READING_SPEED_SEC_PER_CHAR * df["char_count"]

    # ── 2. item-level min-max across all 260 items ────────────────────────
    df["norm_rt_item"] = minmax(df["item_rt"])

    # ── 3. scale score = mean item density ────────────────────────────────
    new_rt = df.groupby(scale_col)["norm_rt_item"].mean().loc[SCALE_ORDER]

    # ── OLD dimension (the bug), shown for contrast ───────────────────────
    total_chars = df.groupby(scale_col)["char_count"].sum().loc[SCALE_ORDER]
    old_rt_total_min = READING_SPEED_SEC_PER_CHAR * total_chars / 60.0
    old_rt_dim = minmax(old_rt_total_min)

    # ── other three dimensions from item_features.csv (pipeline convention) ──
    other = {}
    for dim in OTHER_DIMS:
        other[dim] = minmax(df.groupby(scale_col)[DIM_COLUMN[dim]].mean()).loc[SCALE_ORDER]

    # ── build corrected scale table ───────────────────────────────────────
    s = pd.DataFrame({
        "n_items": df.groupby(scale_col).size().loc[SCALE_ORDER],
        "mean_char_count": df.groupby(scale_col)["char_count"].mean().loc[SCALE_ORDER],
        "old_reading_time_dim": old_rt_dim,
        "new_reading_time_dim": new_rt,
        **{f"norm_{d}": other[d] for d in OTHER_DIMS},
    })

    s["cabi"] = (
        WEIGHTS["reading_time"] * s["new_reading_time_dim"]
        + WEIGHTS["readability"] * s["norm_readability"]
        + WEIGHTS["abstraction"] * s["norm_abstraction"]
        + WEIGHTS["mismatch"] * s["norm_mismatch"]
    )
    s["old_cabi"] = (
        WEIGHTS["reading_time"] * s["old_reading_time_dim"]
        + WEIGHTS["readability"] * s["norm_readability"]
        + WEIGHTS["abstraction"] * s["norm_abstraction"]
        + WEIGHTS["mismatch"] * s["norm_mismatch"]
    )
    s["rank"] = s["cabi"].rank(ascending=False).astype(int)
    s["old_rank"] = s["old_cabi"].rank(ascending=False).astype(int)

    # ── report ────────────────────────────────────────────────────────────
    print("=" * 74)
    print("Old reading_time dimension (TOTAL, the bug) vs new (per-item density)")
    print("=" * 74)
    print(s[["n_items", "mean_char_count", "old_reading_time_dim",
             "new_reading_time_dim"]].round(4).to_string())
    print("\n  The bug made SCL-90 score 1.00 on reading_time; the per-item fix"
          "\n  collapses it to its true short-item density.")

    print("\n" + "=" * 74)
    print("Corrected CABI ranking (equal weights 0.25, per-item reading_time)")
    print("=" * 74)
    cols = ["n_items", "new_reading_time_dim", "norm_readability", "norm_abstraction",
            "norm_mismatch", "cabi", "rank"]
    print(s.sort_values("rank")[cols].round(4).to_string())

    print("\n  Rank change caused by the fix (old -> corrected):")
    for sc in s.sort_values("rank").index:
        r = s.loc[sc]
        arrow = "" if r["old_rank"] == r["rank"] else f"  ({int(r['old_rank'])} -> {int(r['rank'])})"
        print(f"    {int(r['rank'])}. {sc:<9} {r['cabi']:.4f}{arrow}")

    # ── hardcodable dict for the three other dimensions ───────────────────
    print("\n" + "=" * 74)
    print("Other-dimension scores as a hardcodable dict (as the spec suggests)")
    print("=" * 74)
    print("OTHER_DIMS = {")
    for sc in SCALE_ORDER:
        vals = ", ".join(f"{dim}: {s.loc[sc, 'norm_' + dim]:.4f}" for dim in OTHER_DIMS)
        print(f'    "{sc}": {{ {vals} }},')
    print("}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    s.round(4).to_csv(OUT, encoding="utf-8-sig")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
