"""
Phase 1: Load & Validate — Read Excel, validate data integrity, produce master DataFrame.
Input:  data/CABI_scale_database_v3.xlsx
Output: data/processed/items_master.parquet
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "CABI_scale_database_v3.xlsx"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "items_master.parquet"

EXPECTED_COUNTS = {
    "GAD-7": 7,
    "PHQ-9": 9,
    "ASRS": 18,
    "PSQI": 18,    # 19 in metadata; Q10 (bed-partner) excluded per spec
    "SNAP-IV": 26,
    "DASS-42": 42,
    "SCL-90": 90,
    "WFIRS-P": 50,
}

COLUMN_RENAME = {
    "题目ID": "item_id",
    "量表编号": "scale_num",
    "量表缩写": "scale",
    "子量表/因子": "subscale",
    "题号(原)": "item_num",
    "题目中文原文": "text_cn",
    "题目英文(若有)": "text_en",
    "题目类型": "item_type",
    "评分方向": "direction",
    "目标人群": "population",
    "备注": "note",
}

META_COLUMN_RENAME = {
    "量表编号": "scale_num",
    "量表中文名": "scale_cn",
    "量表英文名/缩写": "scale_abbr",
    "总题量": "total_items",
    "填写者": "respondent",
    "适用年龄": "age_range",
    "估计填答时间(分钟)": "est_minutes",
    "费用(元)": "cost_yuan",
    "ADHD关联强度": "adhd_relevance",
    "主要测量构念": "construct",
    "子量表数量": "n_subscales",
    "评分方式": "scoring",
    "中文版引用文献": "cn_reference",
    "题目获取状态": "extraction_status",
    "知网搜索关键词": "cnki_keywords",
    "备注": "note",
}


def load_data():
    print(f"Loading data from: {DATA_PATH}")
    print("=" * 60)

    df_meta = pd.read_excel(DATA_PATH, sheet_name="量表元数据")
    df_items = pd.read_excel(DATA_PATH, sheet_name="题目原文")

    print(f"Metadata sheet: {df_meta.shape[0]} scales × {df_meta.shape[1]} columns")
    print(f"Items sheet:    {df_items.shape[0]} items × {df_items.shape[1]} columns")
    print()

    return df_meta, df_items


def validate(df_meta, df_items):
    errors = []
    warnings = []

    # 1. No empty item texts
    null_texts = df_items["题目中文原文"].isna().sum()
    if null_texts > 0:
        errors.append(f"Found {null_texts} items with empty Chinese text")
    else:
        print("[PASS] All items have non-empty Chinese text")

    # 2. Scale name cross-reference
    item_scales = set(df_items["量表缩写"].unique())
    meta_scales = set(df_meta["量表英文名/缩写"].dropna().unique())
    unmatched = item_scales - meta_scales
    if unmatched:
        errors.append(f"Item scales not in metadata: {unmatched}")
    else:
        print("[PASS] All item scale abbreviations exist in metadata")

    # 3. Per-scale item count validation
    actual_counts = df_items.groupby("量表缩写").size().to_dict()
    print()
    print(f"{'Scale':<10} {'Expected':>8} {'Actual':>8} {'Status':<8}")
    print("-" * 38)
    for scale, expected in sorted(EXPECTED_COUNTS.items()):
        actual = actual_counts.get(scale, 0)
        status = "OK" if actual == expected else "MISMATCH"
        print(f"{scale:<10} {expected:>8} {actual:>8} {status:<8}")
        if actual != expected:
            errors.append(f"{scale}: expected {expected} items, got {actual}")

    extra_scales = set(actual_counts.keys()) - set(EXPECTED_COUNTS.keys())
    if extra_scales:
        warnings.append(f"Scales in data but not in expected list: {extra_scales}")

    # 4. Duplicate item IDs
    dup_ids = df_items[df_items["题目ID"].duplicated(keep=False)]
    if len(dup_ids) > 0:
        errors.append(f"Found {len(dup_ids)} duplicate item IDs")
    else:
        print(f"\n[PASS] All {len(df_items)} item IDs are unique")

    # 5. Item text duplicates (exact)
    dup_texts = df_items[df_items["题目中文原文"].duplicated(keep=False)]
    if len(dup_texts) > 0:
        warnings.append(
            f"Found {len(dup_texts)} items with duplicated text "
            f"(across {dup_texts['量表缩写'].nunique()} scales)"
        )
        print(f"\n[WARN] {len(dup_texts)} items share identical text (may be valid cross-scale overlap)")
        for _, row in dup_texts.iterrows():
            print(f"       {row['题目ID']}: {row['题目中文原文'][:30]}...")
    else:
        print("[PASS] No exact text duplicates")

    print()
    return errors, warnings


def build_master(df_meta, df_items):
    df = df_items.rename(columns=COLUMN_RENAME)

    meta = df_meta.rename(columns=META_COLUMN_RENAME)
    meta_subset = meta[meta["scale_abbr"].isin(df["scale"].unique())][
        ["scale_num", "scale_abbr", "scale_cn", "respondent", "age_range",
         "est_minutes", "construct", "n_subscales"]
    ].rename(columns={"scale_abbr": "scale"})

    df = df.merge(meta_subset, on=["scale_num", "scale"], how="left", suffixes=("", "_meta"))

    df["item_num"] = df["item_num"].astype(str)
    df["text_cn_len"] = df["text_cn"].str.len()

    return df


def print_summary(df):
    print("=" * 60)
    print("MASTER DATAFRAME SUMMARY")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print()

    summary = df.groupby("scale").agg(
        n_items=("item_id", "count"),
        population=("population", "first"),
        subscales=("subscale", "nunique"),
        mean_text_len=("text_cn_len", "mean"),
        max_text_len=("text_cn_len", "max"),
        min_text_len=("text_cn_len", "min"),
    ).sort_values("n_items", ascending=False)

    print(summary.to_string())
    print()
    print(f"Total items: {df.shape[0]}")
    print(f"Total scales: {df['scale'].nunique()}")
    print(f"Mean text length: {df['text_cn_len'].mean():.1f} chars")
    print(f"Max text length:  {df['text_cn_len'].max()} chars ({df.loc[df['text_cn_len'].idxmax(), 'item_id']})")
    print(f"Min text length:  {df['text_cn_len'].min()} chars ({df.loc[df['text_cn_len'].idxmin(), 'item_id']})")


def main():
    df_meta, df_items = load_data()

    errors, warnings = validate(df_meta, df_items)

    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print(f"  ⚠ {w}")
        print()

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  ✗ {e}")
        print("\nAborting due to validation errors.")
        sys.exit(1)

    print("All validation checks passed.")
    print()

    df = build_master(df_meta, df_items)
    print_summary(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"File size: {OUTPUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
