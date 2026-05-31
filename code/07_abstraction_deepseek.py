"""
Phase 4e: DeepSeek Anchored Single-Point Abstractness Scoring

All 260 items scored with anchored prompt (fixed reference examples).
Each item: 3 calls, temperature=0, take mean.
Score 1-5, normalized to 0-1: (score - 1) / 4.

Outputs:
  data/processed/deepseek_anchored_scores.parquet
  Console: distribution + top/bottom 10 + PSQI sanity check
"""

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
import functools
print = functools.partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "processed"

ANCHORED_PROMPT = """请对中文心理量表题目的语义抽象度评分（1-5）。参考以下锚点：

【1分 极具体】"近1个月通常几点起床"（填具体数字）
【1分 极具体】"头痛"（直接的身体症状）
【2分 较具体】"经常在会议中离开座位"（可直接观察的行为）
【3分 中等】"在家中和家人发生争执"（具体事件但含主观判断）
【4分 较抽象】"无法停止担忧"（内在情绪状态）
【5分 极抽象】"对未来看不到希望"（内省的价值判断）

现在评估这道题，只输出一个 1-5 的数字，不要解释：
{item}"""

N_CALLS = 3


def score_all_items(items_df, api_key):
    """Score all items with anchored single-point method."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com",
                    timeout=30.0)
    records = []

    # Resume support
    resume_path = PROC / "deepseek_anchored_partial.parquet"
    done_ids = set()
    if resume_path.exists():
        partial = pd.read_parquet(resume_path)
        done_ids = set(partial["item_id"].values)
        records = partial.to_dict("records")
        print(f"  Resuming: {len(done_ids)} items already scored")

    for idx, (_, row) in enumerate(items_df.iterrows()):
        item_id = row["item_id"]
        if item_id in done_ids:
            continue

        text = row["text_cn"]
        scale = row["scale"]

        scores = []
        for c in range(N_CALLS):
            try:
                resp = client.chat.completions.create(
                    model="deepseek-chat",
                    temperature=0,
                    max_tokens=10,
                    messages=[
                        {"role": "user",
                         "content": ANCHORED_PROMPT.format(item=text)},
                    ],
                )
                raw = resp.choices[0].message.content.strip()
                # Extract first valid digit
                for ch in raw:
                    if ch.isdigit() and 1 <= int(ch) <= 5:
                        scores.append(int(ch))
                        break
            except Exception as e:
                print(f"    [!] API error {item_id} call {c}: {e}")
            time.sleep(0.25)

        if scores:
            raw_mean = np.mean(scores)
            normed = (raw_mean - 1.0) / 4.0
            records.append({
                "item_id": item_id,
                "scale": scale,
                "text_cn": text,
                "raw_scores": str(scores),
                "raw_mean": raw_mean,
                "abstractness": normed,
                "n_valid": len(scores),
            })
        else:
            records.append({
                "item_id": item_id, "scale": scale, "text_cn": text,
                "raw_scores": "[]", "raw_mean": np.nan,
                "abstractness": np.nan, "n_valid": 0,
            })

        n_done = len(records)
        if scores:
            print(f"  [{n_done}/260] {item_id}: {scores} → {normed:.3f}  ({text[:30]})")
        else:
            print(f"  [{n_done}/260] {item_id}: FAILED  ({text[:30]})")

        # Checkpoint every 50
        if n_done % 50 == 0:
            pd.DataFrame(records).to_parquet(resume_path, index=False)
            print(f"    [checkpoint] {n_done} items saved")

    return pd.DataFrame(records)


def main():
    print("Phase 4e: DeepSeek Anchored Single-Point Abstractness")
    print("=" * 70)

    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY not set")
        sys.exit(1)

    items = pd.read_parquet(PROC / "items_master.parquet")
    print(f"Scoring all {len(items)} items...\n")

    result = score_all_items(items, api_key)

    # Save final
    out_path = PROC / "deepseek_anchored_scores.parquet"
    result.to_parquet(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Clean up partial
    resume_path = PROC / "deepseek_anchored_partial.parquet"
    if resume_path.exists():
        resume_path.unlink()

    # ── Sanity Check & Statistics ──
    valid = result.dropna(subset=["abstractness"])

    print(f"\n{'=' * 70}")
    print("SANITY CHECK: PSQI 填空题 (should be 1-2)")
    print(f"{'=' * 70}")
    psqi = result[result["scale"] == "PSQI"].sort_values("item_id")
    for _, r in psqi.iterrows():
        flag = "✓" if r["raw_mean"] <= 2.5 else "⚠" if r["raw_mean"] <= 3.5 else "✗"
        print(f"  {flag} {r['item_id']:<10} raw={r['raw_mean']:.2f} ({r['abstractness']:.3f})  "
              f"{r['text_cn'][:45]}")

    print(f"\n{'=' * 70}")
    print("DISTRIBUTION STATISTICS")
    print(f"{'=' * 70}")
    print(f"  Valid:     {len(valid)}/260")
    print(f"  Raw (1-5): mean={valid['raw_mean'].mean():.3f}  SD={valid['raw_mean'].std():.3f}  "
          f"range=[{valid['raw_mean'].min():.2f}, {valid['raw_mean'].max():.2f}]")
    print(f"  Normed:    mean={valid['abstractness'].mean():.3f}  SD={valid['abstractness'].std():.3f}  "
          f"range=[{valid['abstractness'].min():.3f}, {valid['abstractness'].max():.3f}]")
    print(f"  Quartiles: Q25={valid['abstractness'].quantile(0.25):.3f}  "
          f"Q50={valid['abstractness'].quantile(0.50):.3f}  "
          f"Q75={valid['abstractness'].quantile(0.75):.3f}")

    # Score distribution
    print(f"\n  Raw score distribution:")
    for s in [1, 1.33, 1.67, 2, 2.33, 2.67, 3, 3.33, 3.67, 4, 4.33, 4.67, 5]:
        count = ((valid["raw_mean"] >= s - 0.17) & (valid["raw_mean"] < s + 0.17)).sum()
        if count > 0:
            bar = "█" * count
            print(f"    {s:.1f}: {count:>3} {bar}")

    # Integer distribution
    print(f"\n  Integer score counts (mode across 3 calls):")
    for s in range(1, 6):
        count = ((valid["raw_mean"] >= s - 0.01) & (valid["raw_mean"] <= s + 0.01)).sum()
        total_in_range = ((valid["raw_mean"] >= s - 0.5) & (valid["raw_mean"] < s + 0.5)).sum()
        print(f"    {s}: exact={count}, range [{s-0.5:.1f}-{s+0.5:.1f})={total_in_range}")

    pct_45 = ((valid["raw_mean"] >= 3.5).sum() / len(valid)) * 100
    print(f"\n  % items scoring ≥ 3.5 (maps to 4-5 region): {pct_45:.1f}%")

    # Top/Bottom 10
    sorted_df = valid.sort_values("abstractness")
    print(f"\n{'=' * 70}")
    print("BOTTOM 10 (most concrete)")
    print(f"{'=' * 70}")
    for _, r in sorted_df.head(10).iterrows():
        print(f"  {r['abstractness']:.3f} (raw={r['raw_mean']:.2f}) {r['item_id']:<12} [{r['scale']}]")
        print(f"    {r['text_cn'][:55]}")

    print(f"\n{'=' * 70}")
    print("TOP 10 (most abstract)")
    print(f"{'=' * 70}")
    for _, r in sorted_df.tail(10).iterrows():
        print(f"  {r['abstractness']:.3f} (raw={r['raw_mean']:.2f}) {r['item_id']:<12} [{r['scale']}]")
        print(f"    {r['text_cn'][:55]}")

    # Per-scale
    print(f"\n{'=' * 70}")
    print("PER-SCALE MEAN ABSTRACTNESS")
    print(f"{'=' * 70}")
    scale_stats = valid.groupby("scale")["abstractness"].agg(["mean", "std", "min", "max"])
    scale_stats = scale_stats.sort_values("mean", ascending=False)
    print(scale_stats.round(3).to_string())

    print(f"\n{'=' * 70}")
    print("Waiting for human review before re-running CABI.")


if __name__ == "__main__":
    main()
