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

1. **Reading time** — length-driven effort.
2. **Readability** — HSK vocabulary load, clause length, syntactic depth, negation.
3. **Abstraction** — LLM-rated semantic abstractness (anchored, DeepSeek).
4. **Mismatch** — reader–text difficulty gap, down-weighting proxy (parent/teacher) reports.

## Key findings

- **PHQ-9 ranks among the most cognitively burdensome scales (Top 2–3)** despite
  its brevity — short item count does not mean low per-item difficulty.
- The ranking is **robust across weighting schemes** (equal / PCA / entropy;
  pairwise Spearman ρ ≥ 0.81).
- A second LLM (Qwen) **cross-validates** the DeepSeek abstraction ratings
  (Spearman ρ ≈ 0.66, p ≈ 1e-13).

## Repository layout

```
CABI-chinese-psychometric/
├── data/
│   ├── item_features.csv     # 260 items × derived features (NO text)
│   ├── hsk_lookup.csv        # public HSK 1–6 wordlist
│   └── README_data.md        # data dictionary + source notice
├── code/
│   ├── 01_load_validate.py … 09_llm_crossval.py
│   └── utils/
├── results/
│   ├── tables/               # de-identified result CSVs
│   └── figures/              # 6 submission figures (PDF + PNG)
└── docs/
    └── CABI_TECHNICAL_SPEC.md
```

## Reproducing

```bash
pip install -r requirements.txt

# LLM steps read keys from environment variables (never hard-coded):
export DEEPSEEK_API_KEY=...      # for 07_abstraction_deepseek.py
export QWEN_API_KEY=...          # for 09_llm_crossval.py

python code/06_cabi_index.py     # recompute CABI from item_features
python code/08_weight_robustness.py
```

Steps 01–05 require the raw scale text (not distributed — see
`data/README_data.md`). Steps that only consume `item_features.csv` run directly.

## Citation

If you use this code or the CABI methodology, please cite the accompanying
manuscript (in submission). See [`docs/CABI_TECHNICAL_SPEC.md`](docs/CABI_TECHNICAL_SPEC.md)
for full methodological detail.

## License

Code: [MIT](LICENSE). Scale text: not included, not licensed here — property of
respective copyright holders.
