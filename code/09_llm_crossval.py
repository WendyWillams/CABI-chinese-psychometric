"""
Phase 4f: LLM cross-validation — Qwen vs DeepSeek abstractness.

A second, architecturally-independent LLM (Qwen / Alibaba DashScope) re-rates the
SAME 100 items that DeepSeek anchored-rated, using the IDENTICAL anchored prompt
and the same 3-call / temperature=0 protocol. Inter-LLM agreement is reported as
Spearman rho (rank) and Pearson r. The 100-item subset is frozen by a fixed
random seed for reproducibility.

API key is read from the QWEN_API_KEY environment variable (never hard-coded).
All responses are cached to disk so re-runs are free.

Outputs:
  data/processed/qwen_raw_cache.json
  results/tables/table_llm_cross_validation.csv          (per-item paired scores)
  results/tables/table_llm_cross_validation_summary.csv  (correlation summary)
  Console: n valid, Spearman rho (p), Pearson r (p), score distributions.
"""

import sys
import os
import json
import time
import functools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")
print = functools.partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "results" / "tables"

QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "")
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen-plus"

N_SAMPLE = 100
SEED = 42
N_CALLS = 3

# Identical anchored prompt as DeepSeek (code/15_deepseek_anchored.py) for fairness.
ANCHOR_PROMPT = """请对中文心理量表题目的语义抽象度评分（1-5）。参考以下锚点：

【1分 极具体】"近1个月通常几点起床"（填具体数字）
【1分 极具体】"头痛"（直接的身体症状）
【2分 较具体】"经常在会议中离开座位"（可直接观察的行为）
【3分 中等】"在家中和家人发生争执"（具体事件但含主观判断）
【4分 较抽象】"无法停止担忧"（内在情绪状态）
【5分 极抽象】"对未来看不到希望"（内省的价值判断）

现在评估这道题，只输出一个 1-5 的数字，不要解释：
{item}"""


def main():
    print("=" * 70)
    print("Phase 4f: LLM cross-validation — Qwen vs DeepSeek")
    print("=" * 70)
    if not QWEN_API_KEY:
        print("ERROR: QWEN_API_KEY not set in environment"); return

    master = pd.read_parquet(PROC / "items_master.parquet")
    ds = pd.read_parquet(PROC / "deepseek_anchored_scores.parquet")
    ds = ds.loc[:, ~ds.columns.duplicated()]
    ds_valid = ds.dropna(subset=["raw_mean"])[["item_id", "raw_mean", "abstractness"]]
    ds_valid = ds_valid.rename(columns={"raw_mean": "deepseek_raw",
                                        "abstractness": "deepseek_normed"})

    # Freeze the same 100-item subset (only items DeepSeek validly scored)
    pool = master[["item_id", "scale", "text_cn"]].merge(ds_valid, on="item_id", how="inner")
    n = min(N_SAMPLE, len(pool))
    sample = pool.sample(n=n, random_state=SEED).reset_index(drop=True)
    print(f"Frozen sample: {n} items (seed={SEED}) from {len(pool)} DeepSeek-scored items")
    print(f"Qwen model: {QWEN_MODEL}  |  {N_CALLS} calls/item, temperature=0\n")

    client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL, timeout=30.0)
    cache_path = PROC / "qwen_raw_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    rows = []
    for i, row in sample.iterrows():
        iid = str(row["item_id"])
        text = str(row["text_cn"])
        if iid in cache:
            scores = cache[iid]
        else:
            scores = []
            for c in range(N_CALLS):
                try:
                    resp = client.chat.completions.create(
                        model=QWEN_MODEL,
                        messages=[{"role": "user",
                                   "content": ANCHOR_PROMPT.format(item=text)}],
                        temperature=0.0,
                        max_tokens=10,
                    )
                    raw = resp.choices[0].message.content.strip()
                    for ch in raw:               # first valid 1-5 digit
                        if ch.isdigit() and 1 <= int(ch) <= 5:
                            scores.append(int(ch))
                            break
                except Exception as e:
                    print(f"  ERROR item {iid} call {c}: {e}")
                time.sleep(0.25)
            cache[iid] = scores
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        qwen_raw = float(np.mean(scores)) if scores else np.nan
        rows.append({"item_id": row["item_id"], "scale": row["scale"], "text_cn": text,
                     "qwen_n_valid": len(scores), "qwen_raw": qwen_raw})
        if (i + 1) % 20 == 0:
            print(f"  ...{i + 1}/{n} done")

    qwen = pd.DataFrame(rows)
    qwen["qwen_normed"] = (qwen["qwen_raw"] - 1) / 4.0

    merged = qwen.merge(ds_valid, on="item_id", how="left")
    valid = merged.dropna(subset=["qwen_raw", "deepseek_raw"])
    print(f"\nValid paired scores: {len(valid)}/{n}")

    rho, p_rho = stats.spearmanr(valid["qwen_raw"], valid["deepseek_raw"])
    r, p_r = stats.pearsonr(valid["qwen_raw"], valid["deepseek_raw"])

    print("\n── Inter-LLM agreement (Qwen vs DeepSeek, anchored) ──")
    print(f"  Spearman rho = {rho:.4f}  (p = {p_rho:.3e})")
    print(f"  Pearson  r   = {r:.4f}  (p = {p_r:.3e})")

    print("\n── Score distributions (raw 1-5) ──")
    print(f"  Qwen     : mean={valid['qwen_raw'].mean():.3f}  SD={valid['qwen_raw'].std():.3f}")
    print(f"  DeepSeek : mean={valid['deepseek_raw'].mean():.3f}  SD={valid['deepseek_raw'].std():.3f}")

    # Per-item table
    TABLES.mkdir(parents=True, exist_ok=True)
    out = merged[["item_id", "scale", "text_cn", "qwen_n_valid",
                  "qwen_raw", "qwen_normed", "deepseek_raw", "deepseek_normed"]].copy()
    out = out.sort_values("item_id")
    p1 = TABLES / "table_llm_cross_validation.csv"
    out.round(4).to_csv(p1, index=False, encoding="utf-8-sig")
    print(f"\nSaved per-item table : {p1}")

    # Summary table
    summary = pd.DataFrame([{
        "model_a": f"Qwen/{QWEN_MODEL}",
        "model_b": "DeepSeek/deepseek-chat",
        "n_items": int(len(valid)),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_rho),
        "pearson_r": round(float(r), 4),
        "pearson_p": float(p_r),
        "qwen_mean": round(float(valid["qwen_raw"].mean()), 3),
        "qwen_sd": round(float(valid["qwen_raw"].std()), 3),
        "deepseek_mean": round(float(valid["deepseek_raw"].mean()), 3),
        "deepseek_sd": round(float(valid["deepseek_raw"].std()), 3),
    }])
    p2 = TABLES / "table_llm_cross_validation_summary.csv"
    summary.to_csv(p2, index=False, encoding="utf-8-sig")
    print(f"Saved summary table  : {p2}")

    print("\n" + "=" * 70)
    print("DONE. LLM cross-validation complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
