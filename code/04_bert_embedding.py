"""
Phase 4: BERT Embedding Analysis — Encode 260 items into semantic space,
         compute within/between-scale cosine similarity.
Input:  data/processed/items_master.parquet
Output: data/processed/item_embeddings.npy
        results/tables/table3_embedding_stats.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "items_master.parquet"
EMB_OUT = PROJECT_ROOT / "data" / "processed" / "item_embeddings.npy"
TABLE_OUT = PROJECT_ROOT / "results" / "tables" / "table3_embedding_stats.csv"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]

# paraphrase-multilingual-MiniLM-L12-v2: 384-dim, trained on 50+ languages including Chinese,
# strong performance on semantic similarity tasks.
# Chosen over hfl/chinese-roberta-wwm-ext (768-dim) because:
#   1. Native sentence-level embeddings (no manual mean-pooling needed)
#   2. Multilingual training gives better cross-lingual alignment if English items are added later
#   3. Smaller embedding dimension = faster downstream clustering with minimal quality loss
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def encode_items(texts):
    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print(f"Encoding {len(texts)} items (batch_size=32)...")
    embeddings = model.encode(
        texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True,
    )
    print(f"Embedding shape: {embeddings.shape}")
    return embeddings


def within_scale_similarity(embeddings, scales):
    results = {}
    for scale in SCALE_ORDER:
        mask = scales == scale
        emb = embeddings[mask]
        if len(emb) < 2:
            results[scale] = {"mean_sim": np.nan, "min_sim": np.nan, "max_sim": np.nan}
            continue
        sim = cosine_similarity(emb)
        triu = sim[np.triu_indices_from(sim, k=1)]
        results[scale] = {
            "mean_sim": triu.mean(),
            "min_sim": triu.min(),
            "max_sim": triu.max(),
            "std_sim": triu.std(),
            "n_items": int(mask.sum()),
        }
    return pd.DataFrame(results).T


def between_scale_similarity(embeddings, scales):
    scale_centroids = {}
    for scale in SCALE_ORDER:
        mask = scales == scale
        scale_centroids[scale] = embeddings[mask].mean(axis=0)

    n = len(SCALE_ORDER)
    sim_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            sim_matrix[i, j] = 1 - cosine(scale_centroids[SCALE_ORDER[i]],
                                            scale_centroids[SCALE_ORDER[j]])

    return pd.DataFrame(sim_matrix, index=SCALE_ORDER, columns=SCALE_ORDER)


def find_redundant_pairs(embeddings, item_ids, scales, top_k=15):
    sim = cosine_similarity(embeddings)
    n = len(embeddings)

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if scales[i] != scales[j]:
                pairs.append((sim[i, j], i, j))

    pairs.sort(key=lambda x: -x[0])

    results = []
    for score, i, j in pairs[:top_k]:
        results.append({
            "item_a": item_ids[i],
            "scale_a": scales[i],
            "item_b": item_ids[j],
            "scale_b": scales[j],
            "cosine_sim": score,
        })

    return pd.DataFrame(results)


def main():
    print("Phase 4: BERT Embedding Analysis")
    print("=" * 60)

    df = pd.read_parquet(INPUT_PATH)
    texts = df["text_cn"].tolist()
    item_ids = df["item_id"].values
    scales = df["scale"].values
    print(f"Loaded {len(df)} items from {df['scale'].nunique()} scales\n")

    embeddings = encode_items(texts)

    EMB_OUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMB_OUT, embeddings)
    print(f"Saved embeddings: {EMB_OUT} ({EMB_OUT.stat().st_size / 1024:.1f} KB)\n")

    # Within-scale similarity
    print("Within-scale cosine similarity:")
    within = within_scale_similarity(embeddings, scales)
    print(within.round(3).to_string())
    print()

    # Between-scale centroid similarity
    print("Between-scale centroid similarity matrix:")
    between = between_scale_similarity(embeddings, scales)
    print(between.round(3).to_string())
    print()

    # Top cross-scale redundant pairs
    print("Top 15 most similar cross-scale item pairs:")
    redundant = find_redundant_pairs(embeddings, item_ids, scales, top_k=15)
    for _, row in redundant.iterrows():
        text_a = df.loc[df["item_id"] == row["item_a"], "text_cn"].iloc[0]
        text_b = df.loc[df["item_id"] == row["item_b"], "text_cn"].iloc[0]
        print(f"  {row['cosine_sim']:.3f}  {row['item_a']}({row['scale_a']}) ↔ "
              f"{row['item_b']}({row['scale_b']})")
        print(f"         「{text_a}」")
        print(f"         「{text_b}」")

    # Save tables
    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    within.round(4).to_csv(TABLE_OUT)

    between_out = TABLE_OUT.parent / "table3b_between_scale_sim.csv"
    between.round(4).to_csv(between_out)

    redundant_out = TABLE_OUT.parent / "table3c_redundant_pairs.csv"
    redundant.round(4).to_csv(redundant_out, index=False)

    print(f"\nSaved: {TABLE_OUT}")
    print(f"Saved: {between_out}")
    print(f"Saved: {redundant_out}")

    # Semantic abstraction metric for Phase 6
    # Mean distance from the "concrete vocabulary centroid" (SNAP-IV/WFIRS-P behavioral items)
    concrete_scales = ["SNAP-IV", "WFIRS-P"]
    concrete_mask = np.isin(scales, concrete_scales)
    concrete_centroid = embeddings[concrete_mask].mean(axis=0)

    abstraction = []
    for i in range(len(embeddings)):
        abstraction.append(1 - cosine_similarity(
            embeddings[i].reshape(1, -1), concrete_centroid.reshape(1, -1)
        )[0, 0])
    df_abs = pd.DataFrame({
        "item_id": item_ids,
        "semantic_abstraction": abstraction,
    })
    abs_out = PROJECT_ROOT / "data" / "processed" / "item_abstraction.parquet"
    df_abs.to_parquet(abs_out, index=False)
    print(f"Saved: {abs_out}")

    # Per-scale abstraction summary
    df_abs["scale"] = scales
    abs_by_scale = df_abs.groupby("scale")["semantic_abstraction"].mean()
    abs_by_scale = abs_by_scale.loc[[s for s in SCALE_ORDER if s in abs_by_scale.index]]
    print("\nSemantic abstraction (distance from concrete-vocabulary centroid):")
    print(abs_by_scale.round(3).to_string())

    print("\n" + "=" * 60)
    print("Phase 4 complete.")


if __name__ == "__main__":
    main()
