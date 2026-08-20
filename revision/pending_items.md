# Revision pending items — manuscript 1896440

Items that could not be completed within the revision workflow, either because
they require external resources, the author's input, or a deliberate decision.
Status: open unless marked otherwise.

## 1. MELD-SCH full-name expansion (R1 Minor #2)

The manuscript uses "MELD-SCH" without expanding the acronym (Sections 2.7,
2.9, 4.7; Abstract). The expansion is not stated in the manuscript or the
analysis code, and the source paper (Xu & Li, PLOS ONE 2020, ref 33) was
inaccessible in this environment (network restrictions). **Do not guess the
expansion.** Obtain it from ref 33 and add at the first occurrence in the
Abstract and Section 2.7. If the source does not expand it, treat "MELD-SCH"
as a database proper noun and state that explicitly.

## 2. Word / TIFF figure conversion

- The submission figures were provided to Frontiers in TIFF format
  (300 DPI, RGB, LZW); see `results/figures/frontiers_tiff/`.
- Figures 1–6 were regenerated in this revision (per-item CABI; English-only
  labels; Figure 3 legend moved outside the axes). The regenerated PDF/PNG in
  `results/figures/` must be converted back to the Frontiers TIFF spec before
  resubmission, and the TIFF set in `results/figures/frontiers_tiff/` updated.
- Confirm the manuscript source is converted to a Word (.docx) submission
  artifact (the working copy here is `manuscript.md`, rebuilt from the
  submitted PDF).

## 3. Page numbers / line numbers

`manuscript.md` is a plain-text reconstruction and has no page numbers. The
response letter (`response_letter.md`) cites sections (e.g., "Section 3.9,
Table 5") but not Frontiers page/line numbers. Before submission, replace the
section references with the page/line numbers of the compiled submission
document.

## 4. UMAP/HDBSCAN parameter declaration — reconcile script 12

- The analysis code `code/05_umap_cluster.py` uses `HDBSCAN(min_cluster_size=6)`.
- The manuscript §2.6 has been corrected to "minimum cluster size 6" (matches
  the code).
- The stability analysis `code/12_umap_stability.py` and Supplementary S3 use
  `min_cluster_size=5` (the value stated in the reviewer's R4 #7 request and
  the original manuscript text).
- **Action:** decide the canonical parameter. If 6 is canonical, re-run
  `code/12_umap_stability.py` with `min_cluster_size=6` and update S3 and
  `results/tables/table_umap_stability.csv` accordingly. If 5 is canonical,
  update `code/05_umap_cluster.py` to 5 (which changes the committed
  `table4_cluster_assignments.csv` and the "16 clusters" claim — see item 6).

## 5. DASS-42 citation — verify Chan et al. (2012) covers DASS-42

Reference 22 was changed to Chan et al. (2012), Psychiatry Research
200:879–883, doi 10.1016/j.psychres.2012.06.041 (PMID 22921506). The
bibliographic details are verified, but the abstract was inaccessible in this
environment, so the DASS-42 (42-item) coverage has not been confirmed from the
source. Verify before final submission. (Noted in `response_letter.md`.)

## 6. UMAP "12/16" wording — data vs text

- Committed `results/tables/table4_cluster_assignments.csv` (seed 42,
  min_cluster_size 6) yields 16 clusters, 15 with ≥2 instruments, 12 with ≥3.
- The manuscript now reads "Fifteen of the 16 clusters contained items from
  two or more instruments, including 12 clusters spanning three or more"
  (Abstract, §3.5, §3.6, §4.1, §4.3), with a seed-42/indicative qualifier and a
  stability caveat (§4.7, Supplementary S3).
- Because the projection is unstable (ARI 0.007–0.534 across seeds), the exact
  numbers may change if `code/12_umap_stability.py` is re-run with the
  canonical min_cluster_size (item 4). Re-verify the counts after that decision.

## 7. Response letter — verbatim reviewer quotes (BLOCKED)

`response_letter.md` paraphrases the reviewer comments because the verbatim
reviewer text is not available in this environment. The author's own complete
English response letter (with real quotes) has not been supplied. **Replace the
paraphrased "Reviewer's point" passages with the verbatim comments and, if a
separate letter was prepared, overwrite `response_letter.md` with it.**

## 8. Tables 2 and 3 cell content

The submitted PDF's text layer does not contain Table 2 (readability metrics)
or Table 3 (embedding statistics) cell values; the reconstruction marks them
with `[Baseline note: ...]` placeholders in `manuscript.md`. Supply the cell
content from the source document.
