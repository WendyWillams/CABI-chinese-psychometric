"""
Phase 2: Basic Statistics — Surface-level text metrics (no NLP models).
Input:  data/processed/items_master.parquet
Output: results/tables/table1_basic_stats.csv
        results/figures/fig1_length_distribution.pdf
"""

import re
from pathlib import Path

import jieba
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "items_master.parquet"
TABLE_OUT = PROJECT_ROOT / "results" / "tables" / "table1_basic_stats.csv"
FIG_OUT = PROJECT_ROOT / "results" / "figures" / "fig1_length_distribution.pdf"

CLAUSE_DELIMITERS = re.compile(r"[，,；;。！？!?]")
CHINESE_CHAR = re.compile(r"[一-鿿]")
PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)

# Reading speed: 0.30 s/char — conservative modelling assumption, NOT empirically
# calibrated. Fluent Chinese paragraph reading ≈ 0.10 s/char; 3x slower rate assumed
# for effortful item comprehension. Ranking is invariant to this constant
# (see table_reading_speed_invariance.csv).
READING_SPEED_SEC_PER_CHAR = 0.3

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]

POPULATION_COLORS = {
    "成人": "#4C72B0",
    "儿童": "#DD8452",
}


def compute_item_metrics(df):
    df = df.copy()
    df["char_count"] = df["text_cn"].apply(lambda t: len(CHINESE_CHAR.findall(t)))
    df["punct_count"] = df["text_cn"].apply(lambda t: len(PUNCTUATION.findall(t)))
    df["clause_count"] = df["text_cn"].apply(lambda t: len(CLAUSE_DELIMITERS.split(t)))

    jieba.setLogLevel(20)
    df["words"] = df["text_cn"].apply(lambda t: list(jieba.cut(t)))
    df["word_count"] = df["words"].apply(len)
    df["unique_word_count"] = df["words"].apply(lambda w: len(set(w)))
    df["unique_word_ratio"] = df["unique_word_count"] / df["word_count"]

    df["chars_per_clause"] = df["char_count"] / df["clause_count"]

    return df


def compute_scale_aggregates(df):
    agg = df.groupby("scale").agg(
        n_items=("item_id", "count"),
        population=("population", "first"),
        char_count_mean=("char_count", "mean"),
        char_count_median=("char_count", "median"),
        char_count_max=("char_count", "max"),
        char_count_min=("char_count", "min"),
        char_count_std=("char_count", "std"),
        word_count_mean=("word_count", "mean"),
        word_count_median=("word_count", "median"),
        clause_count_mean=("clause_count", "mean"),
        chars_per_clause_mean=("chars_per_clause", "mean"),
        unique_word_ratio_mean=("unique_word_ratio", "mean"),
        total_chars=("char_count", "sum"),
    )

    agg["total_reading_time_sec"] = agg["total_chars"] * READING_SPEED_SEC_PER_CHAR
    agg["total_reading_time_min"] = agg["total_reading_time_sec"] / 60

    agg = agg.loc[[s for s in SCALE_ORDER if s in agg.index]]
    return agg


def plot_figure1(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [3, 2]})

    # -- Panel A: Box plot of char_count --
    ax = axes[0]
    df_plot = df.copy()
    df_plot["scale"] = pd.Categorical(df_plot["scale"], categories=SCALE_ORDER, ordered=True)
    df_plot = df_plot.sort_values("scale")

    pop_map = {}
    for scale in SCALE_ORDER:
        pop = df_plot.loc[df_plot["scale"] == scale, "population"].iloc[0]
        pop_map[scale] = "儿童" if "儿童" in str(pop) else "成人"

    palette = [POPULATION_COLORS[pop_map[s]] for s in SCALE_ORDER]

    sns.boxplot(
        data=df_plot, x="scale", y="char_count", order=SCALE_ORDER,
        palette=palette, width=0.6, fliersize=3, ax=ax,
    )

    ax.axhline(y=12, color="#E74C3C", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.text(
        7.6, 12.5,
        "Median adult clause-comprehension threshold\n(~12 chars/clause)",
        fontsize=8, color="#E74C3C", ha="right", va="bottom",
    )

    ax.set_xlabel("Instrument (Scale)", fontsize=11)
    ax.set_ylabel("Item Character Count", fontsize=11)
    ax.set_title("A. Item character-count distribution", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=POPULATION_COLORS["成人"], label="Adult instruments"),
        Patch(facecolor=POPULATION_COLORS["儿童"], label="Child instruments (parent-rated)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9)

    # -- Panel B: Total reading time --
    ax2 = axes[1]
    agg = df.groupby("scale")["char_count"].sum().loc[SCALE_ORDER]
    reading_times = agg * READING_SPEED_SEC_PER_CHAR / 60
    colors = [POPULATION_COLORS[pop_map[s]] for s in SCALE_ORDER]

    bars = ax2.barh(SCALE_ORDER, reading_times, color=colors, edgecolor="white", height=0.6)
    for bar, val in zip(bars, reading_times):
        ax2.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f} min", va="center", fontsize=9)

    ax2.set_xlabel("Estimated reading time (min)", fontsize=11)
    ax2.set_title("B. Estimated total reading time", fontsize=13, fontweight="bold")
    ax2.invert_yaxis()

    plt.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIG_OUT}")
    print(f"Saved: {FIG_OUT.with_suffix('.png')}")


def main():
    print("Phase 2: Basic Statistics")
    print("=" * 60)
    print(f"Reading: {INPUT_PATH}")

    df = pd.read_parquet(INPUT_PATH)
    print(f"Loaded {len(df)} items from {df['scale'].nunique()} scales\n")

    df = compute_item_metrics(df)

    agg = compute_scale_aggregates(df)

    print("Per-scale summary:")
    display_cols = [
        "n_items", "char_count_mean", "char_count_median", "char_count_max",
        "char_count_min", "word_count_mean", "chars_per_clause_mean",
        "unique_word_ratio_mean", "total_reading_time_min",
    ]
    print(agg[display_cols].round(2).to_string())
    print()

    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    agg.round(3).to_csv(TABLE_OUT)
    print(f"Saved: {TABLE_OUT}")

    plot_figure1(df)

    # Save item-level metrics for downstream phases
    item_metrics_path = PROJECT_ROOT / "data" / "processed" / "items_with_basic_stats.parquet"
    cols_to_save = [
        "item_id", "scale", "subscale", "text_cn", "population",
        "char_count", "punct_count", "clause_count", "word_count",
        "unique_word_count", "unique_word_ratio", "chars_per_clause",
    ]
    df[cols_to_save].to_parquet(item_metrics_path, index=False)
    print(f"Saved: {item_metrics_path}")

    print("\n" + "=" * 60)
    print("Phase 2 complete.")


if __name__ == "__main__":
    main()
