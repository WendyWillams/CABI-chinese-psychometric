# Response to Reviewers

**Manuscript 1896440** — *Cognitive Accessibility Burden of Psychometric
Instruments in Chinese Psychiatric Assessment: A Computational Linguistics
Analysis*

**Revision summary.** We thank both reviewers for their careful reading and
for the substantive effort they invested in re-computing our data. In this
revision we (i) recomputed the Cognitive Accessibility Burden Index (CABI)
using a per-item reading-time dimension as the reviewer correctly required;
(ii) added the previously-committed-but-unreported categorical agreement
statistics (Cohen's κ) between the two LLM raters; (iii) moved the method-
iteration detail to Supplementary Material; (iv) conducted a UMAP stability
analysis and a post-hoc power analysis; and (v) corrected a series of data-vs-
text inconsistencies (respondent-risk factor, MELD missing-data handling,
DASS-42 citation). All statistics now reproduce exactly from the analysis
pipeline. We respond to each comment below.

*Note on quotations: reviewer comments are paraphrased. Please insert the
verbatim comment text where indicated if required by the journal's format.*

---

## Response to Reviewer 1 (R1)

### R1-Major-1. Human validation of the LLM-based abstraction dimension

**Reviewer's point.** The abstraction dimension rests on DeepSeek-V3 ratings,
and the manuscript did not provide a human gold standard; the reviewer offered
the choice of (a) adding human expert ratings or (b) extensive supplemental
analyses plus an explicit downgrade of the claims' status.

**Our response — we choose option (b).** We agree that LLM ratings are not a
human gold standard, and we have taken three steps. First, we have framed the
entire findings section as exploratory and text-derived, stating explicitly
that they characterise the linguistic features of the instruments and not
measured patient burden. Second, we have substantially strengthened the
automated-validation evidence: we now report quadratic-weighted Cohen's κ
between the two architecturally independent LLMs (κ = 0.625; linear κ =
0.539; unweighted κ = 0.430) on the frozen 100-item subsample, exact agreement
on 59/100 items and agreement within one point on 91/100, and a structured
analysis of the disagreement (33 of 41 discrepant ratings were lower in
Qwen-Plus; agreement was lowest at the mid-scale band, rating ≈ 3, 36%, and at
the abstract end, rating 5, 30%). The 5 × 5 confusion matrix and the
band-stratified agreement table are provided in Supplementary Table S1. This
analysis shows that the residual disagreement is systematic (a monotonic shift
that is removed by the min–max normalisation applied before CABI entry) rather
than random noise. Third, we have rewritten the Limitations paragraph to state
plainly the four relevant caveats (no human gold standard; cross-model
agreement ≠ construct validity; CABI not calibrated to patient data;
multi-level nesting of items within instruments).

A dedicated human-expert validation study is beyond the scope of the present
revision and is identified as the priority next step.

**Where changed.** Abstract (Conclusion sentence now marked "exploratory,
text-derived"); Section 4.1 (positioning sentence added); Section 4.2 (total-
burden caveat added); Section 4.7 (LLM-dependency and multi-level caveats
rewritten); Section 3.7 (cross-model validation paragraph now reports κ);
Supplementary Table S1.

### R1-Major-2. No direct patient comprehension / response-time data

**Reviewer's point.** CABI is computed from item text alone; the manuscript
offered (a) collecting patient data or (b) explicit statement of the
limitation.

**Our response — option (b).** The limitation is stated explicitly in Section
4.7 ("No direct patient comprehension data"): CABI captures linguistic
features that *should* predict comprehension difficulty, and has not been
validated against patient performance. We have additionally softened the
relevant claims in the Abstract, Section 4.1, and Section 4.2 (see R1-Major-1).

**Where changed.** Section 4.7 ("No direct patient comprehension data").

### R1-Major-3. Multi-level structure (items nested in instruments)

**Reviewer's point.** Item-level analyses treat items as independent although
they are nested within eight instruments, so independence-based significance
levels may be inflated.

**Our response.** We agree and have added an explicit statistical caveat in
Section 4.7: unmodelled within-instrument correlation may inflate the
significance of item-level tests. In addition, we addressed the related
statistical concern directly with a post-hoc power analysis of the three
reported Kruskal–Wallis tests (Monte Carlo, 1,000 simulations, group sizes
mirroring the corpus, effect shape taken from the observed scale means,
calibrated to the observed rank epsilon-squared): estimated power is 1.000 for
character count (ε² = 0.307), 0.955 for super-HSK ratio (ε² = 0.106), and
0.193 for the composite readability score (ε² = 0.039). The first two tests
are therefore fully powered; the low readability power is consistent with a
genuinely small between-instrument effect rather than a failure to detect a
large one — which is exactly the conclusion we draw in Section 3.3.

**Where changed.** Section 4.7 (multi-level caveat); new post-hoc power
analysis reported in the response (results in
`results/tables/table_power_analysis.csv`); Section 3.3 wording unchanged but
now supported by the power result.

### R1-Major-4. HSK list as a proxy for L1 Chinese reading proficiency

**Reviewer's point.** The HSK 1–6 wordlist targets second-language learners;
using it as a proxy for common L1 Chinese vocabulary may overstate difficulty
for native readers.

**Our response.** The limitation is stated in Section 4.7 ("HSK as proxy for
L1 proficiency") and we have retained the framing that the super-HSK ratio
reflects *clinical* vocabulary load rather than general L1 reading difficulty.
We note that a full substitution with L1 frequency norms is beyond the present
revision's scope and is listed as future work.

**Where changed.** Section 4.7 ("HSK as proxy for L1 proficiency").

### R1-Q2. Move the method-iteration description to Supplementary Material

**Reviewer's point.** The four-approach iteration (Section 3.7) is detailed and
could be moved to supplementary material to shorten the manuscript.

**Our response.** Done. The full four-approach iteration (BERT semantic
distance, MELD-SCH lexical averaging, LLM probability-weighted prompting, and
anchored single-point rating, including failure analyses and the
anchored-vs-no-anchor validation) is moved verbatim to Supplementary Material
S2. Section 3.7 now contains an 89-word summary of the four approaches and the
reason for the final choice, followed directly by the cross-model validation
paragraph (which now includes the κ results).

**Where changed.** Section 3.7 (replaced by summary); Supplementary Material S2
(full original text preserved).

### R1-Q3. DeepSeek-V3 version / access details and memorisation risk

**Reviewer's point.** Report the specific model version accessed, the access
time window, and the API parameters, and discuss the possibility that
DeepSeek-V3's training corpus contains the scale item text (memorisation
leakage).

**Our response.** Done. Section 2.9 now records that the model was accessed via
the `deepseek-chat` endpoint during the 2025 analysis phase, with each item
rated by three independent calls at temperature 0 and max_tokens 10 using the
anchored prompt reproduced in Section 2.7. Section 4.7 now contains an explicit
memorisation-risk paragraph: the rating task asks the model to judge language
abstractness against anchor exemplars, not to recall scale content; a second
architecturally independent model (Qwen-Plus) converged strongly (Spearman
ρ = 0.656, quadratic-weighted κ = 0.625), and agreement between two models with
different training corpora argues against a single-model memorisation artefact;
and face-valid sanity checks behaved as expected. Even if prior exposure
occurred, the ratings appear to reflect the items' linguistic properties rather
than their provenance.

**Where changed.** Section 2.9; Section 4.7 ("Memorisation risk").

---

## Response to Reviewer 4 (R4)

### R4-#1. CABI reading-time dimension used instrument-total, not per-item, time

**Reviewer's point.** The reviewer is correct. The submitted
`reading_time` dimension used each instrument's **total** reading time, so
SCL-90 — which has the shortest items in the corpus (2.70 s/item) — scored
1.00 on this dimension purely because it has 90 items. One quarter of CABI was
therefore an instrument-length penalty rather than a per-item cognitive-density
signal, contradicting the definition of CABI given in Section 2.7.

**Our response.** We thank the reviewer for re-computing our data; their
correction is fully adopted. We recomputed the entire index with
`reading_time` defined as the **per-item mean reading time** (0.30 s/char ×
mean characters, with character count defined as Chinese ideographs only —
the convention used by the analysis code and the corrected Table 1). All four
dimensions are min–max normalised across the eight instruments; the mismatch
dimension uses the same pairwise-complete data (n = 235) as before. The revised
ranking is:

| Rank | Instrument | CABI (revised) | Rank | Instrument | CABI (submitted) |
|---|---|---|---|---|---|
| 1 | PHQ-9 | 0.889 [0.873, 0.906] | 1 | PHQ-9 | 0.776 |
| 2 | DASS-42 | 0.668 [0.657, 0.678] | 2 | DASS-42 | 0.745 |
| 3 | ASRS | 0.660 [0.642, 0.676] | 4 | ASRS | 0.524 |
| 4 | GAD-7 | 0.493 [0.472, 0.514] | 5 | GAD-7 | 0.470 |
| 5 | SNAP-IV | 0.458 [0.439, 0.480] | 6 | SNAP-IV | 0.448 |
| 6 | SCL-90 | 0.450 [0.428, 0.473] | 3 | SCL-90 | 0.700 |
| 7 | PSQI | 0.266 [0.248, 0.283] | 8 | PSQI | 0.222 |
| 8 | WFIRS-P | 0.259 [0.247, 0.273] | 7 | WFIRS-P | 0.386 |

The two most consequential changes are SCL-90 falling from third to sixth —
its reading-time dimension collapses from 1.00 (total) to 0.00 (per-item,
shortest items) — and ASRS rising to third (longest items, per-item reading
time at the maximum). **The revised results strengthen, rather than weaken,
the core finding**: PHQ-9's margin over the second-ranked instrument widens
from 0.031 (submitted) to 0.221 (revised), and its lead is insensitive to the
weighting scheme (rank #1 under equal, PCA, and entropy weights). The
"lexical compression" interpretation — that a short instrument can impose the
highest *per-item* load precisely because it packs dense clinical concepts
into few items — is supported by the corrected index.

We report the DASS-42 / ASRS boundary honestly: their ±20% sensitivity
intervals ([0.657, 0.678] and [0.642, 0.676]) overlap in [0.657, 0.676], so
the second and third places are presented as an adjacent high-burden pair, not
a strictly ordered #2/#3.

**Where changed.** Section 3.9 (Table 5 and text); Section 3.9.1 (Table 7);
Section 3.10 (Table 6); Section 4.1; Abstract; Conclusion; Figures 4, 5, 6
regenerated from the corrected index.

### R4-#3. Methods promised Cohen's κ but Results did not report it

**Reviewer's point.** Section 2.7 states that cross-model agreement was
quantified by "Spearman ρ, Pearson r, and quadratic-weighted Cohen's κ", but
the Results reported only ρ and r.

**Our response.** The reviewer is correct; the omission is ours. Section 3.7
now reports all three coefficients: quadratic-weighted κ = 0.625
(conventionally interpreted as substantial agreement), linear κ = 0.539, and
unweighted κ = 0.430. Because each item's rating is the mean of three
independent calls and is therefore non-integer, ratings were rounded to the
nearest integer before computing κ, which requires discrete categories. We
also report exact agreement (59/100), agreement within one point (91/100),
the systematic direction of the disagreement (33 of 41 discrepant ratings were
lower in Qwen-Plus, a monotonic shift removed by min–max normalisation), and
the band-stratified agreement; the full 5 × 5 confusion matrix is in
Supplementary Table S1. We note the divergence is concentrated both at the
mid-scale (rating ≈ 3) and at the abstract end (rating 5, the lowest band,
30%), correcting the submitted text which described it as mid-scale only.

**Where changed.** Section 2.7 (one sentence added on rounding for κ);
Section 3.7 (cross-model paragraph); Supplementary Table S1.

### R4-#5. Respondent-risk factor value (0.7 vs 0.5)

**Reviewer's point.** The manuscript text states the respondent-risk factor is
0.7 for parent/teacher-rated instruments; the analysis code uses 0.5.

**Our response.** The reviewer is correct that the text and the code diverged.
The actual value used in all analyses is **0.5**; the manuscript has been
corrected in both places it appeared (Sections 2.7 and 4.7), and no code was
changed. The ranking is insensitive to this parameter within the range at
issue: a systematic sweep of the risk factor from 0.50 to 1.00
(`table_risk_factor_sweep.csv`) leaves PHQ-9 at #1 throughout, DASS-42 at #2,
and ASRS at #3 across 0.50–0.90; the only movement between 0.5 and 0.7 (the
value the text erroneously stated) is a swap between the two bottom-ranked
instruments, PSQI (#7/#8) and WFIRS-P (#8/#7). The top of the ranking, which
carries the paper's central claim, is therefore unchanged.

**Where changed.** Section 2.7; Section 4.7; risk-factor sweep documented in
the response.

### R4-#7. UMAP / HDBSCAN stability

**Reviewer's point.** The cross-scale redundancy claim should not depend on a
single stochastic projection.

**Our response.** We ran a dedicated stability analysis. Re-running the UMAP +
HDBSCAN pipeline under four random seeds (42, 7, 123, 2024) with the
manuscript's parameters, plus a control clustering the raw 384-d embeddings
with HDBSCAN (cosine), produced between 4 and 24 clusters with pairwise
Adjusted Rand Indices (ARI) ranging from 0.007 to 0.534 — i.e., the exact
partition is **not stable across seeds**. We therefore present the
cross-scale cluster structure as indicative rather than as a precisely
replicated partition (seed-42 run), state this explicitly in Section 4.7, and
provide the full per-setting cluster counts, cross-scale proportions, and ARI
matrix in Supplementary S3. We emphasise that the most robust redundancy
evidence is the top-similarity item-pair analysis (Section 3.4), which does
not depend on the projection.

**Where changed.** Section 3.5 (qualifier added); Section 4.7 ("UMAP-cluster
stability"); Supplementary S3; `results/tables/table_umap_stability.csv`.

### R4-#10. DASS-42 citation

**Reviewer's point.** The manuscript cites Gong et al. (2010) for the DASS-42,
but that paper validates the Chinese DASS-21.

**Our response.** The reviewer is correct. Our corpus is the full 42-item DASS
(14 items per subscale, original numbering), so citing a DASS-21 validation was
wrong. We replaced reference 22 with Chan et al. (2012), *Extending the
utility of the Depression Anxiety Stress Scale by examining its psychometric
properties in Chinese settings*, Psychiatry Research 200:879–883
(doi: 10.1016/j.psychres.2012.06.041), and updated Section 2.1 accordingly.
*Editorial note: the bibliographic details of Chan et al. (2012) are verified
(PubMed PMID 22921506); the authors will double-check that the paper's DASS-42
(42-item) coverage is confirmed in its abstract before final submission.*

**Where changed.** Section 2.1; Reference 22.

### R4-#4 / R4-#6. Wording: "statistically independent"; redundancy claim

**Reviewer's point.** (i) "Statistically independent" overstates what a max
|r| < 0.70 result supports; (ii) the redundancy claim should be qualified.

**Our response.** (i) Section 3.8 and Section 4.1 now say "limited pairwise
collinearity (max |r| = 0.384, below the 0.70 threshold)" and state that the
dimensions are not claimed to be statistically independent. (ii) Section 4.3
now notes that the top-similarity pairs are hotspots identified from the
pairwise-similarity distribution, not evidence about the full distribution,
and that cross-instrument similarity may reflect intentional construct
overlap (e.g., depression and anxiety) rather than accidental redundancy.

**Where changed.** Section 3.8; Section 4.1; Section 4.3.

---

We hope these revisions address the reviewers' concerns. We are grateful for
the reviewers' detailed and constructive comments, which materially improved
both the accuracy and the transparency of the manuscript.
