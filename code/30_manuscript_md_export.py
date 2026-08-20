"""
Manuscript markdown export — rebuild an editable markdown baseline from the
submitted PDF (1896440_Manuscript.PDF) for git-based revision tracking.

The Frontiers submission is a compiled PDF; PDFs cannot hold tracked changes,
so this script reproduces the manuscript text as manuscript.md. Every revision
task then edits manuscript.md and commits separately, so changes are visible
as git diffs (rule 4 of the R4 revision workflow).

What the script does:
  1. Extract per-page text with pypdf.
  2. Strip layout artifacts: 'In review' watermarks, the repeated title/authors
     header block on the first body page, and blank runs.
  3. Reflow wrapped lines into paragraphs (line-ending hyphen -> join without
     space).
  4. Emit markdown headings for section markers (N, N.N, Abstract, Keywords,
     References, ...).

Tables (1-7) and figure captions are emitted as clearly delimited blocks for
manual reconstruction from results/tables/*.csv — the raw PDF table extraction
is not reliable and the numbers must match the repo data, not the PDF text.

Input : 1896440_Manuscript.PDF (repo root)
Output: manuscript.md (repo root)
"""

import re
import sys
from pathlib import Path

import pypdf

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "1896440_Manuscript.PDF"
OUT = ROOT / "manuscript.md"

SECTION_RE = re.compile(r"^([1-6](?:\.\d+){0,2})\s+[A-Z]")
SPECIAL_HEADS = ["Abstract", "Keywords", "References", "Acknowledgments",
                 "Introduction", "Methods", "Results", "Discussion",
                 "Conclusion", "Data availability statement",
                 "Generative AI disclosure", "Funding statement",
                 "Ethics statements", "Conflict of interest statement",
                 "Credit Author Statement", "Scope Statement"]

# Header block at the top of the first body page (page 4 of the PDF).
PAGE4_HEADER = {
    "Cognitive Accessibility Burden of Psychometric Instruments in Chinese",
    "Psychiatric Assessment: A Computational Linguistics Analysis",
    "Wendi Zhong¹*, Guohao Zhang¹, Xianyi Tang¹, Jinghan Zheng¹",
    "¹Guangzhou Huashang College, Guangzhou, China",
    "*Correspondence: Wendi Zhong, zhongwendi20@qq.com",
    "ORCID: Wendi Zhong 0009-0005-2083-8964",
    "Article type: Original Research. Section: Computational Psychiatry. Word count (body text):",
    "approximately 6,500 words. Figures: 6. Tables: 7.",
}


def extract_pages(path: Path) -> list[str]:
    reader = pypdf.PdfReader(path)
    return [(p.extract_text() or "") for p in reader.pages]


def clean_page(text: str, page_no: int) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines()]
    # drop the 'In review' watermark and empty lines
    lines = [ln for ln in lines if ln and ln.lower() != "in review"]
    if page_no == 4:
        lines = [ln for ln in lines if ln not in PAGE4_HEADER]
    return lines


def reflow(lines: list[str]) -> list[str]:
    """Group contiguous non-empty lines into paragraphs (PDF wraps lines)."""
    paras: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if SECTION_RE.match(ln) or ln in SPECIAL_HEADS or ln.startswith("Table ") \
                or ln.startswith("Figure ") or ln.startswith("H1a") or ln.startswith("H1b") \
                or ln.startswith("H2") or ln.startswith("H3"):
            if buf:
                paras.append(" ".join(buf))
                buf = []
            paras.append(ln)
            continue
        if not ln:
            if buf:
                paras.append(" ".join(buf))
                buf = []
        else:
            if buf:
                prev = buf[-1]
                if prev.endswith("-"):
                    buf[-1] = prev[:-1] + "-" + ln
                else:
                    buf.append(ln)
            else:
                buf.append(ln)
    if buf:
        paras.append(" ".join(buf))
    return paras


def main():
    if not PDF.exists():
        sys.exit(f"PDF not found: {PDF}")
    pages = extract_pages(PDF)

    out: list[str] = []
    for i, txt in enumerate(pages, start=1):
        lines = clean_page(txt, i)
        skip_until = None
        for para in reflow(lines):
            if skip_until:
                if para == skip_until:
                    skip_until = None
                continue
            # The submission-metadata abstract (page 2) duplicates the main-text
            # abstract (page 4); keep only the latter so edits do not diverge.
            if i == 2 and para == "Abstract":
                skip_until = "Funding statement"
                continue
            if SECTION_RE.match(para):
                m = SECTION_RE.match(para)
                level = "##" if "." in m.group(1) else "#"
                out.append(f"{level} {para}")
            elif para in SPECIAL_HEADS or para.startswith("Table ") \
                    or para.startswith("Figure "):
                out.append(f"**{para}**")
            else:
                out.append(para)
        out.append("")  # page gap

    OUT.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {OUT} ({len(out)} lines, {sum(len(p) for p in out)} chars)")


if __name__ == "__main__":
    main()
