# CABI — Cognitive Accessibility Burden Index for Chinese Psychiatric Scales

An NLP pipeline that quantifies the **cognitive / linguistic burden** that
routinely-used Chinese psychiatric rating scales place on respondents, and
ranks eight common instruments by a composite **Cognitive Accessibility Burden
Index (CABI)**.

> **Copyright:** This repository contains **only derived numeric features and
> analysis code** — never the copyrighted scale text. See
> [`data/README_data.md`](data/README_data.md) and [`LICENSE`](LICENSE).

## What this measures

For 260 items across 8 scales (GAD-7, PHQ-9, ASRS, PSQI, SNAP-IV, DASS-42,
WFIRS-P, SCL-90), CABI combines four normalized dimensions:

1. **Reading time** — per-item mean reading time (0.30 s/char × mean characters,
   Chinese-ideograph count). Computed **per item**, not as an instrument total.
2. **Readability** — HSK vocabulary load, clause length, syntactic depth, negation.
3. **Abstraction** — LLM-rated semantic abstractness (anchored single-point, DeepSeek-V3).
4. **Mismatch** — reader–text difficulty gap, down-weighting proxy (parent/teacher) reports.

## Key findings

- **PHQ-9 ranks first on per-item cognitive density** (CABI ≈ 0.889) despite
  being a 9-item screener — short item count does not mean low per-item
  difficulty. SCL-90, the longest scale with the shortest items, falls to sixth
  once reading time is measured per item.
- The ranking is **robust across weighting schemes** (equal / PCA / entropy;
  pairwise Spearman ρ ≥ 0.74) and across ±20% weight perturbation.
- A second LLM (Qwen) **cross-validates** the DeepSeek abstraction ratings
  (Spearman ρ ≈ 0.66, p ≈ 1e-13; quadratic-weighted Cohen's κ = 0.625).

## Repository layout

```
CABI-chinese-psychometric/
├── data/
│   ├── item_features.csv     # 260 items × derived features (NO text)
│   ├── hsk_lookup.csv        # public HSK 1–6 wordlist
│   └── README_data.md        # data dictionary + source notice
├── code/
│   ├── 01_load_validate.py … 09_llm_crossval.py    # core pipeline
│   ├── 10_llm_kappa.py        # Qwen vs DeepSeek Cohen's κ
│   ├── 11_cabi_per_item.py    # CABI with per-item reading time (primary)
│   ├── 12_umap_stability.py   # UMAP/HDBSCAN stability across seeds
│   ├── 13_power_analysis.py   # post-hoc Kruskal–Wallis power
│   ├── 20_charcount_convention.py      # char-count convention robustness
│   ├── 21_cabi_peritem.py              # per-item CABI + total burden index
│   ├── 22_table5_audit.py              # audit of submitted Table 5
│   ├── 23_risk_factor_sweep.py         # risk-factor sensitivity
│   ├── 24_fix_reading_time_dimension.py
│   ├── 25_punctuation_char_count.py
│   ├── 30_manuscript_md_export.py      # PDF → markdown (working copy)
│   ├── 31_regenerate_figures.py        # per-item Figures 4–6
│   ├── 32_fix_fig3_legend.py           # Figure 3 legend/label fixes
│   └── utils/
├── results/
│   ├── tables/               # de-identified result CSVs (incl. per-item CABI,
│   │                         #   table_umap_stability.csv, table_power_analysis.csv)
│   ├── tables/revision/      # R1/R4 revision result tables
│   ├── figures/              # 6 submission figures (PDF + PNG)
│   └── figures/revision/     # revision figures
├── docs/
│   └── CABI_TECHNICAL_SPEC.md
├── manuscript.md             # working markdown copy of the manuscript (revision aid)
├── response_letter.md        # point-by-point response to reviewers
└── revision/
    └── pending_items.md      # open items before resubmission
```

## Reproducing

```bash
pip install -r requirements.txt

# LLM steps read keys from environment variables (never hard-coded):
export DEEPSEEK_API_KEY=...      # for 07_abstraction_deepseek.py
export QWEN_API_KEY=...          # for 09_llm_crossval.py

python code/11_cabi_per_item.py  # primary per-item CABI
python code/12_umap_stability.py # UMAP stability (R4)
python code/13_power_analysis.py # post-hoc power (R1)
```

Steps 01–05 require the raw scale text (not distributed — see
`data/README_data.md`). Steps that only consume `item_features.csv` run directly.

## Revision (R1/R4)

- `manuscript.md` — working markdown copy rebuilt from the submitted PDF (the
  submitted PDF itself is not distributed).
- `response_letter.md` — point-by-point response to reviewers R1 and R4.
- `revision/pending_items.md` — open items to resolve before resubmission.

## Citation

If you use this code or the CABI methodology, please cite the accompanying
manuscript (in submission). See [`docs/CABI_TECHNICAL_SPEC.md`](docs/CABI_TECHNICAL_SPEC.md)
for full methodological detail.

## License

Code: [MIT](LICENSE). Scale text: not included, not licensed here — property of
respective copyright holders.
