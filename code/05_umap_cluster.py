"""
Phase 5: Clustering & Visualization — Project embeddings to 2D, identify semantic
         clusters, visualize cross-scale overlap (paper centerpiece figure).
Input:  data/processed/item_embeddings.npy, data/processed/items_master.parquet
Output: results/figures/fig3_umap_projection.pdf
        results/figures/fig3b_cluster_dendrogram.pdf
        results/tables/table4_cluster_assignments.csv
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import HDBSCAN

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMB_PATH = PROJECT_ROOT / "data" / "processed" / "item_embeddings.npy"
ITEMS_PATH = PROJECT_ROOT / "data" / "processed" / "items_master.parquet"
FIG_UMAP = PROJECT_ROOT / "results" / "figures" / "fig3_umap_projection.pdf"
FIG_DENDRO = PROJECT_ROOT / "results" / "figures" / "fig3b_cluster_dendrogram.pdf"
TABLE_OUT = PROJECT_ROOT / "results" / "tables" / "table4_cluster_assignments.csv"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]

SCALE_COLORS = {
    "GAD-7": "#E41A1C", "PHQ-9": "#377EB8", "ASRS": "#4DAF4A", "PSQI": "#984EA3",
    "SNAP-IV": "#FF7F00", "DASS-42": "#A65628", "WFIRS-P": "#F781BF", "SCL-90": "#666666",
}

# Broad construct categories (for marker shapes)
CONSTRUCT_KEYWORDS = {
    "抑郁 Depression": ["抑郁", "自杀"],
    "焦虑/恐惧 Anxiety": ["焦虑", "恐怖", "恐惧", "压力", "Stress", "Anxiety"],
    "睡眠 Sleep": ["睡眠", "入睡", "催眠", "日间"],
    "注意/多动 ADHD": ["注意", "多动", "对立违抗", "A部分", "B部分"],
    "躯体化 Somatic": ["躯体", "精神运动"],
    "功能损害 Functional": ["家庭", "学习", "生活技能", "自我观念", "社会活动", "冒险"],
}
CONSTRUCT_DEFAULT = "其他 Other"

CONSTRUCT_MARKERS = {
    "抑郁 Depression": "o",
    "焦虑/恐惧 Anxiety": "^",
    "睡眠 Sleep": "s",
    "注意/多动 ADHD": "D",
    "躯体化 Somatic": "v",
    "功能损害 Functional": "P",
    "其他 Other": "X",
}


def map_construct(subscale):
    s = str(subscale)
    for construct, keywords in CONSTRUCT_KEYWORDS.items():
        if any(kw in s for kw in keywords):
            return construct
    return CONSTRUCT_DEFAULT


def run_umap(embeddings):
    print("Running UMAP projection (768→2)...")
    # cosine metric matches how the embeddings were compared in Phase 4;
    # random_state=42 ensures reproducibility (disables parallelism but data is small).
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
    coords = reducer.fit_transform(embeddings)
    print(f"  Projected to shape {coords.shape}")
    return coords


def run_clustering(coords):
    # HDBSCAN on the 2D UMAP coordinates rather than the raw 384-dim embeddings:
    # density-based clustering suffers in high dimensions (distance concentration),
    # so the standard UMAP+HDBSCAN pipeline clusters the low-dim projection.
    print("Running HDBSCAN clustering on UMAP coordinates...")
    clusterer = HDBSCAN(min_cluster_size=6, min_samples=3, metric="euclidean")
    labels = clusterer.fit_predict(coords)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    print(f"  Found {n_clusters} clusters, {n_noise} noise points")
    return labels


def plot_umap(df, coords):
    df = df.copy()
    df["umap_x"] = coords[:, 0]
    df["umap_y"] = coords[:, 1]

    fig, ax = plt.subplots(figsize=(13, 10))

    for scale in SCALE_ORDER:
        for construct in list(CONSTRUCT_MARKERS.keys()):
            mask = (df["scale"] == scale) & (df["construct_cat"] == construct)
            if mask.sum() == 0:
                continue
            ax.scatter(
                df.loc[mask, "umap_x"], df.loc[mask, "umap_y"],
                c=SCALE_COLORS[scale], marker=CONSTRUCT_MARKERS[construct],
                s=70, alpha=0.75, edgecolors="white", linewidths=0.5,
            )

    ax.set_xlabel("UMAP Dimension 1", fontsize=12)
    ax.set_ylabel("UMAP Dimension 2", fontsize=12)
    ax.set_title(
        "260个量表题目的语义空间投影\n"
        "Cross-instrument semantic overlap reveals redundancy in routine assessment packages",
        fontsize=13, fontweight="bold", pad=15,
    )

    # Two legends: color = scale, shape = construct
    from matplotlib.lines import Line2D
    scale_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SCALE_COLORS[s],
               markersize=10, label=s) for s in SCALE_ORDER
    ]
    construct_handles = [
        Line2D([0], [0], marker=CONSTRUCT_MARKERS[c], color="w", markerfacecolor="#444444",
               markersize=10, label=c) for c in CONSTRUCT_MARKERS
    ]

    leg1 = ax.legend(handles=scale_handles, title="量表 Scale (color)",
                     loc="upper left", fontsize=9, title_fontsize=10, framealpha=0.9)
    ax.add_artist(leg1)
    ax.legend(handles=construct_handles, title="构念 Construct (shape)",
              loc="lower right", fontsize=9, title_fontsize=10, framealpha=0.9)

    plt.tight_layout()
    FIG_UMAP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_UMAP, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_UMAP.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIG_UMAP}")
    print(f"Saved: {FIG_UMAP.with_suffix('.png')}")


def plot_dendrogram(df, embeddings):
    # Cluster scale centroids for an interpretable scale-level dendrogram
    centroids = []
    for scale in SCALE_ORDER:
        mask = (df["scale"] == scale).values
        centroids.append(embeddings[mask].mean(axis=0))
    centroids = np.array(centroids)

    Z = linkage(centroids, method="average", metric="cosine")

    fig, ax = plt.subplots(figsize=(10, 6))
    dendrogram(Z, labels=SCALE_ORDER, ax=ax, leaf_font_size=11, color_threshold=0.3)
    ax.set_title("量表语义相似性层次聚类树状图\nHierarchical Clustering of Scale Semantic Centroids",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Cosine Distance", fontsize=11)
    plt.tight_layout()
    fig.savefig(FIG_DENDRO, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DENDRO.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIG_DENDRO}")
    print(f"Saved: {FIG_DENDRO.with_suffix('.png')}")


def analyze_clusters(df):
    print("\nCluster composition (cross-scale mixing = redundancy hotspots):")
    print("-" * 60)
    for cluster_id in sorted(df["cluster"].unique()):
        if cluster_id == -1:
            continue
        sub = df[df["cluster"] == cluster_id]
        scales_in = sub["scale"].value_counts()
        n_scales = len(scales_in)
        marker = "  <-- HOTSPOT" if n_scales >= 3 else ""
        print(f"Cluster {cluster_id}: {len(sub)} items, {n_scales} scales{marker}")
        print(f"  {dict(scales_in)}")


def main():
    print("Phase 5: Clustering & Visualization")
    print("=" * 60)

    embeddings = np.load(EMB_PATH)
    df = pd.read_parquet(ITEMS_PATH)
    print(f"Loaded {embeddings.shape[0]} embeddings ({embeddings.shape[1]}-dim)\n")

    df["construct_cat"] = df["subscale"].apply(map_construct)
    print("Construct category distribution:")
    print(df["construct_cat"].value_counts().to_string())
    print()

    coords = run_umap(embeddings)
    labels = run_clustering(coords)
    df["cluster"] = labels
    df["umap_x"] = coords[:, 0]
    df["umap_y"] = coords[:, 1]

    plot_umap(df, coords)
    plot_dendrogram(df, embeddings)
    analyze_clusters(df)

    out_cols = ["item_id", "scale", "subscale", "construct_cat", "text_cn",
                "cluster", "umap_x", "umap_y"]
    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    df[out_cols].to_csv(TABLE_OUT, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {TABLE_OUT}")

    print("\n" + "=" * 60)
    print("Phase 5 complete.")


if __name__ == "__main__":
    main()
