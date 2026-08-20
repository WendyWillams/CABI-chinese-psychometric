"""
Phase 12: UMAP / HDBSCAN stability analysis (R4 point 7).

The manuscript's cross-scale-redundancy claim ("15 of 16 UMAP clusters span
two or more instruments") must not depend on a single UMAP projection. This
script repeats the pipeline under four UMAP random seeds (42, 7, 123, 2024)
with the manuscript's parameters (n_neighbors=15, min_dist=0.1,
metric="cosine", HDBSCAN min_cluster_size=6), and adds a control that clusters
the raw 384-d embeddings with HDBSCAN (cosine) without any UMAP projection.

For each setting it reports: number of clusters, cross-scale cluster
proportion, and the pairwise Adjusted Rand Index (ARI) between settings.

Output: results/tables/table_umap_stability.csv
Reads only cached data (data/processed/item_embeddings.npy,
data/item_features.csv). No API calls.
"""

import sys
import functools
from pathlib import Path

import numpy as np
import pandas as pd
import umap
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMB = PROJECT_ROOT / "data" / "processed" / "item_embeddings.npy"
FEAT = PROJECT_ROOT / "data" / "item_features.csv"
OUT = PROJECT_ROOT / "results" / "tables" / "table_umap_stability.csv"

SEEDS = [42, 7, 123, 2024]
UMAP_PARAMS = dict(n_neighbors=15, min_dist=0.1, metric="cosine")
# min_cluster_size=6 to match code/05_umap_cluster.py and the corrected Sec 2.6
HDB_PARAMS = dict(min_cluster_size=6, min_samples=3)


def run_setting(emb, seed, use_umap=True):
    if use_umap:
        r = umap.UMAP(**UMAP_PARAMS, random_state=seed)
        coords = r.fit_transform(emb)
        lab = HDBSCAN(metric="euclidean", **HDB_PARAMS).fit_predict(coords)
        label = f"UMAP seed={seed}"
    else:
        lab = HDBSCAN(metric="cosine", **HDB_PARAMS).fit_predict(emb)
        label = "HDBSCAN on 384-d (cosine)"
    return label, lab


def summarize(lab, scale_list):
    n_clusters = len(set(lab)) - (1 if -1 in lab else 0)
    n_noise = int((lab == -1).sum())
    n_cross = 0
    for c in set(lab):
        if c == -1:
            continue
        scales = {scale_list[i] for i, l in enumerate(lab) if l == c}
        if len(scales) >= 2:
            n_cross += 1
    return n_clusters, n_noise, n_cross


def main():
    emb = np.load(EMB)
    feat = pd.read_csv(FEAT)
    scale_list = feat["scale"].tolist()   # positional, same order as embeddings
    print(f"Embeddings: {emb.shape}  items: {len(feat)}")

    results = {}
    labels = {}
    print("\nPer-setting clustering:")
    for seed in SEEDS:
        label, lab = run_setting(emb, seed, use_umap=True)
        n_cl, n_noise, n_cross = summarize(lab, scale_list)
        results[label] = dict(n_clusters=n_cl, n_noise=n_noise, n_cross=n_cross)
        labels[label] = lab
        print(f"  {label:<14} clusters={n_cl:<3} noise={n_noise:<3} cross-scale={n_cross} "
              f"({n_cross / n_cl:.2f})")
    label_c, lab_c = run_setting(emb, None, use_umap=False)
    n_cl, n_noise, n_cross = summarize(lab_c, scale_list)
    results[label_c] = dict(n_clusters=n_cl, n_noise=n_noise, n_cross=n_cross)
    labels[label_c] = lab_c
    print(f"  {label_c:<30} clusters={n_cl:<3} noise={n_noise:<3} cross-scale={n_cross} "
          f"({n_cross / n_cl:.2f})")

    # pairwise ARI
    keys = list(labels.keys())
    print("\nPairwise Adjusted Rand Index (ARI):")
    ari = pd.DataFrame(np.nan, index=keys, columns=keys)
    for a in keys:
        for b in keys:
            if a == b:
                ari.loc[a, b] = 1.0
            else:
                ari.loc[a, b] = adjusted_rand_score(labels[a], labels[b])
    print(ari.round(3).to_string())

    table = pd.DataFrame(results).T
    table.index.name = "setting"
    table["frac_cross"] = (table["n_cross"] / table["n_clusters"]).round(3)
    table["min_ARI"] = ari.min(axis=1).round(3)
    table = table.sort_index()

    # saved table: settings x ARI plus summary
    out_df = table.copy()
    for k in keys:
        out_df[f"ARI_vs_{k}"] = ari[k].round(3)
    out_df = out_df.reset_index()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_df.round(3).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {OUT}")

    # interpretation
    min_ari = ari.values[~np.eye(len(ari), dtype=bool)].min()
    print(f"\nInterpretation: minimum pairwise ARI = {min_ari:.3f}")
    if min_ari >= 0.7:
        print("  -> clustering is STABLE across projections/seeds.")
    elif min_ari >= 0.4:
        print("  -> clustering is MODERATELY stable; report settings together.")
    else:
        print("  -> clustering is UNSTABLE; caveat the cross-scale claim.")


if __name__ == "__main__":
    main()
