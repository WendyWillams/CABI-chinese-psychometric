# CABI Technical Specification

Cognitive Accessibility Burden Index (CABI) for Chinese psychiatric rating scales.

## 1. Scope & data

- **Corpus:** 260 items, 8 instruments (GAD-7, PHQ-9, ASRS, PSQI, SNAP-IV,
  DASS-42, WFIRS-P, SCL-90).
- **Unit of analysis:** the item stem (the text the respondent reads).
- **Published artifacts:** numeric features only (`data/item_features.csv`).
  Raw item text is copyrighted and excluded.

## 2. Four CABI dimensions

All dimensions are min–max normalized to [0, 1] across the 8 scales before
combination.

### 2.1 Reading time (`norm_reading_time`)
Total characters per scale × a fixed reading rate (≈0.3 s/char), aggregated to
scale level. Captures length-driven completion effort.

### 2.2 Readability (`norm_readability`)
Item-level composite (mean of normalized):
- characters per clause,
- % advanced vocabulary (above HSK 5 / not in HSK 1–6),
- Sun readability index,
- syntactic depth (HanLP dependency parse, with a rule-based fallback),
- negation count.

### 2.3 Abstraction (`norm_abstraction`)
LLM **anchored single-point** rating. Each item scored 1–5 against fixed anchor
exemplars (concrete → abstract), 3 calls at temperature 0, mean taken,
normalized `(mean − 1) / 4`. Primary model: DeepSeek. Anchoring controls scale
drift and makes scores comparable across items.

### 2.4 Mismatch (`norm_mismatch`)
`vocab_difficulty × risk_factor`, where:
- `vocab_difficulty` = mean of normalized advanced-word % and MELD-based
  abstractness,
- `risk_factor` = 0.5 for parent/teacher-rated (proxy) instruments, 1.0 otherwise
  — a literate proxy reporter reduces the reader–text mismatch.

## 3. Index aggregation

CABI = weighted sum of the four normalized dimensions. Baseline uses **equal
weights** (0.25 each):

```
CABI = 0.25·reading + 0.25·readability + 0.25·abstraction + 0.25·mismatch
```

## 4. Robustness analyses

### 4.1 Weight sensitivity (±20%)
Each weight perturbed ±20%; CABI recomputed to produce per-scale min/max bands
(`cabi_min`, `cabi_max`). Rankings are stable within bands (see Figure 5).

### 4.2 Alternative weighting schemes
- **PCA weighting:** weights ∝ squared PC1 loadings — emphasizes the
  highest-variance dimensions (abstraction, mismatch).
- **Entropy (information) weighting:** dimensions with greater dispersion get
  higher weight; in practice near-equal here.

Pairwise Spearman ρ between Equal / PCA / Entropy rankings ≥ 0.81 (all p < 0.05).
**PHQ-9 stays in the Top 3 under all three schemes** (ranks 1 / 1 / 2).

### 4.3 Inter-LLM cross-validation
The abstraction ratings are re-derived by a second, architecturally independent
LLM (Qwen, `qwen-plus`) on a frozen 100-item subset (seed 42) using the
identical anchored prompt and protocol. Agreement with DeepSeek:
Spearman ρ ≈ 0.66, Pearson r ≈ 0.68 (both p < 1e-12) — convergent validity for
the abstraction construct, not single-model artifact.

## 5. Reproducibility & safety

- All randomized steps fixed (UMAP `random_state=42`, sampling seed 42).
- LLM API keys read from environment variables; responses cached locally and
  git-ignored.
- The public repository is produced by a de-identification build step that
  strips all item text and free-form Chinese metadata, then asserts no CJK text
  remains in any published CSV.

## 6. Figures

| Figure | Content |
|--------|---------|
| 1 | Item character-count distribution + total reading time |
| 2 | Readability metrics heatmap |
| 3 | UMAP semantic projection of 260 items (cross-instrument overlap) |
| 4 | CABI four-dimension radar |
| 5 | CABI ranking with ±20% weight sensitivity |
| 6 | Three-weight ranking robustness (Equal / PCA / Entropy) |
