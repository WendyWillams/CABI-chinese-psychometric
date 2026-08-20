"""
Shared builders for the R4 revision analyses (scripts 20_ onwards).

Centralises the item-level feature assembly and the CABI arithmetic so that
every revision script computes the four dimensions identically. Mirrors the
construction in code/06_cabi_index.py, with two deliberate differences that
are the subject of the revision:

  1. reading_time is aggregated PER ITEM (mean), not as a per-scale total.
     R4 point 1: CABI claims to measure per-item cognitive density, so a
     total-burden quantity cannot sit inside it.
  2. The character-counting convention is explicit and switchable, because
     the submitted manuscript and the code used different ones (see
     20_charcount_convention.py).

Everything else — readability, abstraction, mismatch, the 0.5 proxy risk
factor, equal 0.25 weights — is unchanged from the published pipeline.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROC = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "results" / "tables"
REV_TABLES = TABLES / "revision"
REV_FIGS = PROJECT_ROOT / "results" / "figures" / "revision"

SCALE_ORDER = ["GAD-7", "PHQ-9", "ASRS", "PSQI", "SNAP-IV", "DASS-42", "WFIRS-P", "SCL-90"]

# Proxy (parent/teacher-rated) instruments are discounted on the mismatch
# dimension. The published pipeline uses 0.5; the manuscript text saying 0.7
# is a text error, confirmed by the user 2026-08-20.
PROXY_RISK_FACTOR = 0.5

# Reading speed constant. NOTE: the provenance comment in
# code/02_surface_metrics.py:30 attributes this to "Sun & Just, 2011", which
# is UNVERIFIED as of 2026-08-20. Do not present it as a confirmed citation.
# Because reading_time is min-max normalised before entering CABI, this
# constant cannot affect any ranking (verified empirically in
# 20_charcount_convention.py).
READING_SPEED_SEC_PER_CHAR = 0.30

CHINESE_CHAR = re.compile(r"[一-鿿]")

DIMENSIONS = ["reading_time", "readability", "abstraction", "mismatch"]
EQUAL_WEIGHTS = {d: 0.25 for d in DIMENSIONS}


def minmax(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0.0


def build_item_level() -> pd.DataFrame:
    """Item-level feature table (n=260), both char-count conventions included."""
    master = pd.read_parquet(PROC / "items_master.parquet")
    anchored = pd.read_parquet(PROC / "deepseek_anchored_scores.parquet")
    anchored = anchored.loc[:, ~anchored.columns.duplicated()]
    read = pd.read_parquet(PROC / "items_readability.parquet")
    meld = pd.read_parquet(PROC / "items_with_hybrid_abstractness.parquet")

    df = master[["item_id", "scale", "respondent", "text_cn"]].copy()

    # Two character-counting conventions (see 20_charcount_convention.py)
    txt = df["text_cn"].astype(str)
    df["char_cjk"] = txt.apply(lambda t: len(CHINESE_CHAR.findall(t)))   # code convention
    df["char_all"] = txt.apply(len)                                      # submitted-manuscript convention

    df = df.merge(anchored[["item_id", "abstractness"]], on="item_id", how="left")
    df = df.merge(read[["item_id", "readability_composite", "pct_advanced_total"]],
                  on="item_id", how="left")
    df = df.merge(meld[["item_id", "meld_abstractness"]], on="item_id", how="left")
    df = df.rename(columns={"abstractness": "abstraction"})

    df["risk_factor"] = df["respondent"].apply(
        lambda r: PROXY_RISK_FACTOR if ("家长" in str(r) or "教师" in str(r)) else 1.0)

    df["vocab_difficulty"] = (minmax(df["pct_advanced_total"]) +
                              minmax(df["meld_abstractness"])) / 2.0
    df["mismatch_raw"] = df["vocab_difficulty"] * df["risk_factor"]

    return df.drop(columns=["text_cn"])


def build_scale_level(item_df: pd.DataFrame,
                      char_col: str = "char_cjk",
                      sec_per_char: float = READING_SPEED_SEC_PER_CHAR,
                      mismatch_col: str = "mismatch_raw") -> pd.DataFrame:
    """Aggregate to scale level and min-max normalise the four dimensions.

    reading_time is the PER-ITEM mean, which is the correction R4 asked for.
    """
    g = item_df.groupby("scale")
    out = pd.DataFrame({
        "n_items": g.size(),
        "mean_char": g[char_col].mean(),
        "total_char": g[char_col].sum(),
        "readability_composite": g["readability_composite"].mean(),
        "abstraction": g["abstraction"].mean(),
        "mismatch_raw": g[mismatch_col].mean(),
        "vocab_difficulty": g["vocab_difficulty"].mean(),
        "risk_factor": g["risk_factor"].first(),
        "respondent": g["respondent"].first(),
    }).loc[SCALE_ORDER]

    out["reading_time_peritem_sec"] = sec_per_char * out["mean_char"]
    out["total_reading_time_min"] = sec_per_char * out["total_char"] / 60.0

    out["norm_reading_time"] = minmax(out["reading_time_peritem_sec"])
    out["norm_readability"] = minmax(out["readability_composite"])
    out["norm_abstraction"] = minmax(out["abstraction"])
    out["norm_mismatch"] = minmax(out["mismatch_raw"])
    return out


def compute_cabi(scale_df: pd.DataFrame, weights: dict | None = None) -> pd.Series:
    w = weights or EQUAL_WEIGHTS
    return (w["reading_time"] * scale_df["norm_reading_time"]
            + w["readability"] * scale_df["norm_readability"]
            + w["abstraction"] * scale_df["norm_abstraction"]
            + w["mismatch"] * scale_df["norm_mismatch"])


def ranked(scale_df: pd.DataFrame, cabi: pd.Series, name: str = "cabi") -> pd.DataFrame:
    out = scale_df.copy()
    out[name] = cabi
    out = out.sort_values(name, ascending=False)
    out[f"{name}_rank"] = range(1, len(out) + 1)
    return out
