# Data Dictionary & Source Notice

## ⚠️ Copyright notice

This repository **does not contain the original text** of any psychiatric rating
scale. The Chinese-language versions of these instruments are copyrighted by
their respective authors and publishers. We publish only **derived numeric
linguistic features** keyed by anonymous item IDs — these cannot reconstruct the
original wording.

To obtain the scale items themselves, consult the primary sources listed at the
bottom of this file.

---

## `item_features.csv`

260 items × 8 columns. One row per scale item. **No item text.**

| Column | Type | Description |
|--------|------|-------------|
| `item_id` | str | Anonymous identifier, `<SCALE>_<NN>` (e.g. `PHQ9_08`). |
| `scale` | str | Instrument abbreviation (GAD-7, PHQ-9, ASRS, PSQI, SNAP-IV, DASS-42, WFIRS-P, SCL-90). |
| `char_count` | int | Number of Chinese characters in the item stem. |
| `super_hsk_ratio` | float | Proportion of tokens above HSK level 5 / not in the HSK 1–6 list (advanced-vocabulary load). |
| `readability_composite` | float | Normalized 0–1 composite of clause length, advanced-word %, Sun readability, syntactic depth, and negation count. |
| `abstraction` | float | Semantic abstractness, 0–1. LLM anchored single-point rating (DeepSeek, 3 calls, temperature 0), normalized `(score−1)/4`. |
| `mismatch` | float | Reader–text difficulty mismatch: vocabulary difficulty × respondent risk factor (parent/teacher-rated items down-weighted ×0.5). |
| `cabi_score` | float | Scale-level Cognitive Accessibility Burden Index (propagated to each item of that scale for convenience). |

## `hsk_lookup.csv`

Public HSK (Hanyu Shuiping Kaoshi) graded vocabulary list, levels 1–6, used to
compute `super_hsk_ratio`. Public reference data.

---

## How to reproduce features from raw scale text

The raw item text lives in a private workbook that is **excluded from this repo**
by `.gitignore`. With your own authorized copy of the instruments, the pipeline
in `code/` regenerates every feature:

```
code/01_load_validate.py      → load & validate items
code/02_surface_metrics.py    → char counts, reading time
code/03_readability.py        → HSK / readability composite
code/04_bert_embedding.py     → sentence embeddings
code/05_umap_cluster.py       → UMAP projection + clustering
code/06_cabi_index.py         → CABI index
code/07_abstraction_deepseek.py → LLM abstraction (needs DEEPSEEK_API_KEY)
code/08_weight_robustness.py  → PCA / entropy weighting
code/09_llm_crossval.py       → DeepSeek vs Qwen agreement (needs QWEN_API_KEY)
```

---

## Primary sources for the scale text

Obtain the original / validated Chinese items from the publishers or the
validation literature, e.g.:

- **SCL-90** — Derogatis, L.R. (1977); Chinese validation: 王征宇 (1984).
- **PHQ-9 / GAD-7** — Kroenke & Spitzer; Chinese validation discussion in the
  PHQ/GAD literature.
- **DASS-42** — Lovibond & Lovibond (1995); Chinese version: Chan et al. (2012),
  *Psychiatry Research*, 200(2-3), 879-883.
  NOTE: do **not** cite Gong et al. (2010) here — that paper validates the
  21-item short form (DASS-21), not the 42-item version analysed in this study.
- **PSQI** — Buysse et al. (1989); Chinese version: Liu et al. (1996).
- **ASRS** — Kessler et al. (2005), WHO Adult ADHD Self-Report Scale.
- **SNAP-IV** — Swanson et al.; Chinese norms in the ADHD literature.
- **WFIRS-P** — Weiss Functional Impairment Rating Scale – Parent Report.

> Replace the citations above with the exact editions/translations you used,
> matching the References section of the manuscript.
