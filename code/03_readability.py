"""
Phase 3: Chinese Readability Analysis — Multi-dimensional readability scores per item.
Input:  data/processed/items_master.parquet, data/processed/hsk_levels.csv
Output: results/tables/table2_readability.csv
        results/figures/fig2_readability_heatmap.pdf
"""

import sys
from pathlib import Path

import jieba
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.chinese_readability import (
    hsk_level_stats,
    load_hsk_dict,
    sun_readability,
    syntactic_complexity,
)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "items_master.parquet"
HSK_PATH = PROJECT_ROOT / "data" / "processed" / "hsk_levels.csv"
TABLE_OUT = PROJECT_ROOT / "results" / "tables" / "table2_readability.csv"
FIG_OUT = PROJECT_ROOT / "results" / "figures" / "fig2_readability_heatmap.pdf"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]


def try_hanlp_dep_parsing(texts):
    """Attempt HanLP dependency parsing; return syntactic depth per item or None."""
    try:
        import hanlp
        print("Loading HanLP dependency parser (first run downloads model ~200MB)...")
        dep = hanlp.load(hanlp.pretrained.dep.CTB9_DEP_ELECTRA_SMALL)
        tok = hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH)

        depths = []
        for i, text in enumerate(texts):
            tokens = tok(text)
            tree = dep(tokens)
            max_depth = compute_tree_depth(tree)
            depths.append(max_depth)
            if (i + 1) % 50 == 0:
                print(f"  Parsed {i+1}/{len(texts)} items...")

        print(f"  Parsed all {len(texts)} items.")
        return depths
    except Exception as e:
        print(f"HanLP dep parsing unavailable ({type(e).__name__}: {e})")
        print("Using rule-based syntactic depth proxy instead.")
        return None


def compute_tree_depth(tree):
    """Compute max depth from HanLP CoNLL-style dependency tree."""
    n = len(tree)
    children = {i: [] for i in range(n)}
    roots = []
    for i, (token, head, rel) in enumerate(tree):
        if head == 0:
            roots.append(i)
        else:
            children[head - 1].append(i)

    def depth(node):
        if not children[node]:
            return 1
        return 1 + max(depth(c) for c in children[node])

    return max((depth(r) for r in roots), default=1)


def compute_readability(df, hsk_dict):
    jieba.setLogLevel(20)

    records = []
    for _, row in df.iterrows():
        text = row["text_cn"]
        tokens = list(jieba.cut(text))

        hsk = hsk_level_stats(tokens, hsk_dict)
        syn = syntactic_complexity(text, tokens)

        pct_advanced = hsk["pct_not_in_hsk"] + hsk["pct_above_hsk5"]
        sun_r = sun_readability(syn["chars_per_clause"], pct_advanced)

        records.append({
            "item_id": row["item_id"],
            "scale": row["scale"],
            "subscale": row["subscale"],
            "text_cn": text,
            "population": row["population"],
            **hsk,
            **syn,
            "pct_advanced_total": pct_advanced,
            "sun_readability": sun_r,
        })

    return pd.DataFrame(records)


def add_hanlp_depth(df_read, texts):
    depths = try_hanlp_dep_parsing(texts)
    if depths is not None:
        df_read["hanlp_depth"] = depths
        df_read["syntactic_depth"] = depths
    else:
        df_read["hanlp_depth"] = np.nan
        df_read["syntactic_depth"] = df_read["syntactic_depth_proxy"]
    return df_read


def compute_composite(df_read):
    metrics = ["chars_per_clause", "pct_advanced_total", "sun_readability",
               "syntactic_depth", "negation_count"]

    for m in metrics:
        col = f"{m}_norm"
        vals = df_read[m]
        vmin, vmax = vals.min(), vals.max()
        if vmax > vmin:
            df_read[col] = (vals - vmin) / (vmax - vmin)
        else:
            df_read[col] = 0.0

    norm_cols = [f"{m}_norm" for m in metrics]
    df_read["readability_composite"] = df_read[norm_cols].mean(axis=1)
    return df_read


def make_scale_table(df_read):
    metrics = [
        "chars_per_clause", "pct_not_in_hsk", "pct_advanced_total",
        "mean_hsk_level", "sun_readability", "syntactic_depth",
        "negation_count", "double_negation", "readability_composite",
    ]
    agg = df_read.groupby("scale")[metrics].mean()
    agg = agg.loc[[s for s in SCALE_ORDER if s in agg.index]]
    return agg


def plot_heatmap(scale_table):
    display_metrics = {
        "chars_per_clause": "字/子句\nChars/Clause",
        "pct_not_in_hsk": "超HSK词占比\n%Non-HSK",
        "pct_advanced_total": "高级词占比\n%Advanced",
        "mean_hsk_level": "平均HSK等级\nMean HSK Lv",
        "sun_readability": "孙氏可读性\nSun R",
        "syntactic_depth": "句法深度\nSyn Depth",
        "readability_composite": "综合可读性\nComposite",
    }

    data = scale_table[list(display_metrics.keys())].copy()
    data.columns = list(display_metrics.values())

    # Normalize per column for color mapping
    data_norm = (data - data.min()) / (data.max() - data.min() + 1e-9)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        data_norm, annot=data.round(2).values, fmt="",
        cmap="YlOrRd", linewidths=0.8, linecolor="white",
        xticklabels=data.columns, yticklabels=data.index,
        cbar_kws={"label": "归一化难度 (Normalized Difficulty)", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("各量表可读性指标热力图\nReadability Metrics Heatmap by Scale", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIG_OUT}")
    print(f"Saved: {FIG_OUT.with_suffix('.png')}")


def print_h2_test(scale_table):
    """Test H2: Does SCL-90 score higher on readability difficulty than ASRS despite shorter items?"""
    print("\n" + "=" * 60)
    print("H2 Preliminary Test: SCL-90 vs ASRS")
    print("=" * 60)
    scl = scale_table.loc["SCL-90"]
    asrs = scale_table.loc["ASRS"]
    print(f"{'Metric':<25} {'SCL-90':>10} {'ASRS':>10} {'SCL>ASRS?':>10}")
    print("-" * 58)
    for m in ["chars_per_clause", "pct_not_in_hsk", "pct_advanced_total",
              "sun_readability", "readability_composite"]:
        s, a = scl[m], asrs[m]
        cmp = "YES" if s > a else "NO"
        print(f"{m:<25} {s:>10.3f} {a:>10.3f} {cmp:>10}")


def main():
    print("Phase 3: Chinese Readability Analysis")
    print("=" * 60)

    df = pd.read_parquet(INPUT_PATH)
    hsk_dict = load_hsk_dict(str(HSK_PATH))
    print(f"Loaded {len(df)} items, HSK dictionary: {len(hsk_dict)} words\n")

    print("Computing readability metrics...")
    df_read = compute_readability(df, hsk_dict)

    print("Attempting HanLP dependency parsing...")
    df_read = add_hanlp_depth(df_read, df["text_cn"].tolist())

    df_read = compute_composite(df_read)

    scale_table = make_scale_table(df_read)
    print("\nPer-scale readability summary:")
    print(scale_table.round(3).to_string())

    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    scale_table.round(4).to_csv(TABLE_OUT)
    print(f"\nSaved: {TABLE_OUT}")

    plot_heatmap(scale_table)

    # Save item-level readability for downstream
    item_out = PROJECT_ROOT / "data" / "processed" / "items_readability.parquet"
    df_read.to_parquet(item_out, index=False)
    print(f"Saved: {item_out}")

    print_h2_test(scale_table)

    print("\n" + "=" * 60)
    print("Phase 3 complete.")


if __name__ == "__main__":
    main()
