"""
Regenerate submission Figure 3 (UMAP projection) with a readability fix.

R1 flagged figures where legend/labels occlude data. The submitted Figure 3
drew the 8-entry scale legend INSIDE the upper-left of the axes, covering a
dense region of the 260-item projection. This script redraws Figure 3 with the
scale legend moved outside the plot (right margin) and the construct legend
made more transparent.

It reads the COMMITTED umap_x / umap_y coordinates from
table4_cluster_assignments.csv, so the projection and the 16-cluster /
12-cross-scale result in the manuscript are unchanged — only the legend
placement is altered. It does NOT recompute UMAP or clustering, and does not
touch table4.

Output: results/figures/Figure3_umap_projection.pdf / .png (submission names)
"""

import sys
import functools
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLE = PROJECT_ROOT / "results" / "tables" / "table4_cluster_assignments.csv"
FIGS = PROJECT_ROOT / "results" / "figures"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]
SCALE_COLORS = {
    "GAD-7": "#E41A1C", "PHQ-9": "#377EB8", "ASRS": "#4DAF4A", "PSQI": "#984EA3",
    "SNAP-IV": "#FF7F00", "DASS-42": "#A65628", "WFIRS-P": "#F781BF", "SCL-90": "#666666",
}
# table4_cluster_assignments.csv stores construct_cat in English-only labels;
# build the marker map from the data at runtime so it always matches.
CONSTRUCT_MARKERS = ["o", "^", "s", "D", "v", "P", "X"]


def main():
    df = pd.read_csv(TABLE, encoding="utf-8-sig")
    print(f"Loaded {len(df)} points from {TABLE.name}")

    # sanity check the committed clustering still matches the manuscript's headline
    n_clusters = df["cluster"].nunique() - (1 if (df["cluster"] == -1).any() else 0)
    n_hot = sum(1 for _, g in df[df["cluster"] != -1].groupby("cluster")
                if g["scale"].nunique() >= 2)
    print(f"Committed clusters: {n_clusters} (cross-scale: {n_hot})")

    # construct categories as stored in the committed table (English labels)
    constructs = sorted(df["construct_cat"].unique())
    construct_map = {c: CONSTRUCT_MARKERS[i % len(CONSTRUCT_MARKERS)]
                     for i, c in enumerate(constructs)}
    print(f"Construct categories in data: {constructs}")

    fig, ax = plt.subplots(figsize=(13, 10))
    for scale in SCALE_ORDER:
        for construct in constructs:
            mask = (df["scale"] == scale) & (df["construct_cat"] == construct)
            if mask.sum() == 0:
                continue
            ax.scatter(
                df.loc[mask, "umap_x"], df.loc[mask, "umap_y"],
                c=SCALE_COLORS[scale], marker=construct_map[construct],
                s=70, alpha=0.75, edgecolors="white", linewidths=0.5,
            )

    ax.set_xlabel("UMAP Dimension 1", fontsize=12)
    ax.set_ylabel("UMAP Dimension 2", fontsize=12)
    ax.set_title(
        "Semantic embedding projection of 260 items\n"
        "Cross-instrument semantic overlap reveals redundancy in routine assessment packages",
        fontsize=13, fontweight="bold", pad=15,
    )

    scale_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SCALE_COLORS[s],
               markersize=10, label=s) for s in SCALE_ORDER
    ]
    construct_handles = [
        Line2D([0], [0], marker=construct_map[c], color="w", markerfacecolor="#444444",
               markersize=10, label=c) for c in constructs
    ]

    # scale legend OUTSIDE the axes (was upper-left, inside, occluding points)
    leg1 = ax.legend(handles=scale_handles, title="Scale (color)",
                     loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9,
                     title_fontsize=10, framealpha=0.9)
    ax.add_artist(leg1)
    ax.legend(handles=construct_handles, title="Construct (shape)",
              loc="lower right", fontsize=9, title_fontsize=10, framealpha=0.7)

    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "Figure3_umap_projection.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out.name} (+ .png)")


if __name__ == "__main__":
    main()
