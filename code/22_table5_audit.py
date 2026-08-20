"""
Revision task 1.8: cell-by-cell audit of the manuscript's printed Table 5.

Two questions:
  (a) Which printed cells disagree with results/tables/table_cabi_final.csv?
  (b) For the disagreeing cells, does some OTHER artifact in the project
      (an earlier CABI version, a differently-normalised column) reproduce the
      printed value? If the printed table was assembled from an intermediate
      run, then Tables 2/3/4/7 need the same audit.

(b) is done by brute force: every numeric column of every results table in
both the public repo and the original working directory is scanned for a
value matching each printed cell within the 2-dp rounding tolerance.

Outputs:
  results/tables/revision/table_manuscript_table5_diff.csv   (8x4 diff matrix)
  results/tables/revision/table_manuscript_table5_sources.csv (forensic matches)
"""

import sys
import functools
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.revision_common import SCALE_ORDER, TABLES, REV_TABLES

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

ALT_TABLES = Path("C:/Users/HP/Desktop/CABI_project/results/tables")

DIMS = ["norm_reading_time", "norm_readability", "norm_abstraction", "norm_mismatch"]

# Values as printed in the submitted manuscript's Table 5.
PRINTED = pd.DataFrame(
    [[0.106, 1.00, 1.00, 1.00, 0.776],
     [0.81,  0.49, 0.92, 0.76, 0.745],
     [1.00,  0.44, 0.58, 0.78, 0.700],
     [0.46,  0.52, 0.55, 0.57, 0.524],
     [0.00,  0.10, 0.78, 0.64, 0.470],
     [0.47,  0.64, 0.45, 0.18, 0.448],
     [0.61,  0.49, 0.45, 0.00, 0.386],
     [0.27,  0.00, 0.00, 0.62, 0.222]],
    index=["PHQ-9", "DASS-42", "SCL-90", "ASRS", "GAD-7", "SNAP-IV", "WFIRS-P", "PSQI"],
    columns=DIMS + ["cabi"],
)

# A value printed to 2 dp can differ from the true value by up to 0.005.
# Allow a hair more for the 3-dp entries; anything beyond this is a real
# discrepancy, not rounding.
TOL = 0.0051


def diff_matrix():
    print("=" * 78)
    print("1.8 (a)  Printed Table 5  vs  table_cabi_final.csv")
    print("=" * 78)
    csv = pd.read_csv(TABLES / "table_cabi_final.csv", encoding="utf-8-sig", index_col=0)

    rows = []
    for sc in PRINTED.index:
        for d in DIMS + ["cabi"]:
            p, c = PRINTED.loc[sc, d], csv.loc[sc, d]
            rows.append({"scale": sc, "dimension": d, "printed": p, "csv": c,
                         "diff": p - c, "abs_diff": abs(p - c),
                         "beyond_rounding": abs(p - c) > TOL})
    diff = pd.DataFrame(rows)

    wide = diff.pivot(index="scale", columns="dimension", values="diff").loc[
        PRINTED.index, DIMS + ["cabi"]]
    flag = diff.pivot(index="scale", columns="dimension", values="beyond_rounding").loc[
        PRINTED.index, DIMS + ["cabi"]]

    print("\n  Signed difference (printed - csv):")
    print("  " + wide.round(4).to_string().replace("\n", "\n  "))
    print("\n  Beyond rounding tolerance (|diff| > 0.0051):")
    print("  " + flag.to_string().replace("\n", "\n  "))

    bad = diff[diff["beyond_rounding"]]
    print(f"\n  Discrepant cells: {len(bad)}/{len(diff)}")
    for _, r in bad.iterrows():
        print(f"    {r['scale']:<9} {r['dimension']:<18} "
              f"printed {r['printed']:.3f}  csv {r['csv']:.4f}  diff {r['diff']:+.4f}")

    # Row-sum check: do the printed cells reproduce the printed CABI?
    print("\n  Row-sum consistency of the PRINTED cells:")
    print(f"    {'scale':<9} {'sum/4':>8} {'printed CABI':>13} {'delta':>9}  status")
    for sc in PRINTED.index:
        m = PRINTED.loc[sc, DIMS].mean()
        d = m - PRINTED.loc[sc, "cabi"]
        print(f"    {sc:<9} {m:>8.4f} {PRINTED.loc[sc,'cabi']:>13.3f} {d:>+9.4f}  "
              f"{'OK' if abs(d) <= TOL else 'INCONSISTENT'}")

    diff.round(5).to_csv(REV_TABLES / "table_manuscript_table5_diff.csv",
                         index=False, encoding="utf-8-sig")
    print(f"\n  Saved: {REV_TABLES / 'table_manuscript_table5_diff.csv'}")
    return diff


def forensic_search(diff):
    print("\n" + "=" * 78)
    print("1.8 (b)  Do the discrepant printed values come from another artifact?")
    print("=" * 78)

    sources = []
    for folder, tag in [(TABLES, "repo"), (ALT_TABLES, "orig")]:
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*.csv")):
            try:
                t = pd.read_csv(f, encoding="utf-8-sig")
            except Exception:
                continue
            # locate a scale-name column
            key = next((c for c in t.columns
                        if t[c].astype(str).isin(SCALE_ORDER).sum() >= 6), None)
            if key is None:
                continue
            t = t.set_index(key)
            for col in t.columns:
                v = pd.to_numeric(t[col], errors="coerce")
                if v.notna().sum() < 6:
                    continue
                # Some tables carry one row per item, so a scale name can repeat.
                # Collapse to the first value per scale to keep lookups scalar.
                v = v.groupby(level=0).first()
                sources.append((f"{tag}:{f.name}", col, v))

    print(f"  Scanning {len(sources)} numeric columns across "
          f"{len({s[0] for s in sources})} tables\n")

    bad = diff[diff["beyond_rounding"] & (diff["dimension"] != "cabi")]
    hits = []
    for _, r in bad.iterrows():
        sc, dim, target = r["scale"], r["dimension"], r["printed"]
        found = []
        for fname, col, v in sources:
            if sc in v.index and pd.notna(v.get(sc)) and abs(v.get(sc) - target) <= TOL:
                found.append(f"{fname}::{col}={v.get(sc):.4f}")
                hits.append({"scale": sc, "dimension": dim, "printed": target,
                             "source_file": fname, "source_column": col,
                             "source_value": float(v.get(sc))})
        status = "; ".join(found) if found else "-- NO MATCH ANYWHERE --"
        print(f"  {sc:<9} {dim:<18} printed {target:.3f}  ->  {status}")

    out = pd.DataFrame(hits)
    if len(out):
        out.round(5).to_csv(REV_TABLES / "table_manuscript_table5_sources.csv",
                            index=False, encoding="utf-8-sig")
        print(f"\n  Saved: {REV_TABLES / 'table_manuscript_table5_sources.csv'}")
        print("\n  Match counts by source table:")
        print("  " + out["source_file"].value_counts().to_string().replace("\n", "\n  "))
    else:
        print("\n  No artifact in either project reproduces any discrepant printed value.")
    return out


def main():
    print("Revision task 1.8: manuscript Table 5 cell-by-cell audit")
    print("#" * 78)
    REV_TABLES.mkdir(parents=True, exist_ok=True)
    d = diff_matrix()
    forensic_search(d)
    print("\n" + "#" * 78)
    print("Task 1.8 complete.")


if __name__ == "__main__":
    main()
