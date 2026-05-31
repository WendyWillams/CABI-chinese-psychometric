"""
Utility functions for Chinese readability analysis.
"""

import re
from functools import lru_cache

import pandas as pd

CLAUSE_DELIMITERS = re.compile(r"[，,；;。！？!?]")
CHINESE_CHAR = re.compile(r"[一-鿿]")
NEGATION_WORDS = {"不", "没", "没有", "无", "未", "非", "别", "勿", "莫", "否"}
DOUBLE_NEG_PATTERNS = [
    re.compile(r"不[^，。；！？]{0,4}不"),
    re.compile(r"没[^，。；！？]{0,4}没"),
    re.compile(r"非[^，。；！？]{0,4}不"),
    re.compile(r"无不"),
    re.compile(r"不无"),
    re.compile(r"不能不"),
    re.compile(r"不得不"),
]
SUBORDINATE_MARKERS = {"如果", "假如", "即使", "虽然", "尽管", "因为", "由于", "所以",
                       "因此", "以便", "为了", "除非", "无论", "不管", "只要", "只有",
                       "当", "在…时", "而", "但", "但是", "然而", "却", "或者",
                       "还是", "以及", "并且", "而且"}


@lru_cache(maxsize=1)
def load_hsk_dict(path):
    df = pd.read_csv(path, encoding="utf-8")
    return dict(zip(df["word"], df["level"]))


def hsk_level_stats(tokens, hsk_dict):
    if not tokens:
        return {"hsk_max": 0, "pct_above_hsk5": 0.0, "pct_not_in_hsk": 0.0,
                "mean_hsk_level": 0.0, "n_tokens_matched": 0}

    content_tokens = [t for t in tokens if CHINESE_CHAR.search(t)]
    if not content_tokens:
        return {"hsk_max": 0, "pct_above_hsk5": 0.0, "pct_not_in_hsk": 0.0,
                "mean_hsk_level": 0.0, "n_tokens_matched": 0}

    levels = []
    not_found = 0
    for t in content_tokens:
        lv = hsk_dict.get(t)
        if lv is not None:
            levels.append(lv)
        else:
            not_found += 1

    n = len(content_tokens)
    above5 = sum(1 for lv in levels if lv > 5) / n if n > 0 else 0
    pct_not = not_found / n if n > 0 else 0
    mean_lv = sum(levels) / len(levels) if levels else 0

    return {
        "hsk_max": max(levels) if levels else 0,
        "pct_above_hsk5": above5,
        "pct_not_in_hsk": pct_not,
        "mean_hsk_level": mean_lv,
        "n_tokens_matched": len(levels),
    }


def syntactic_complexity(text, tokens):
    clauses = CLAUSE_DELIMITERS.split(text)
    clauses = [c for c in clauses if c.strip()]
    n_clauses = max(len(clauses), 1)

    cn_chars = len(CHINESE_CHAR.findall(text))
    chars_per_clause = cn_chars / n_clauses

    neg_count = sum(1 for t in tokens if t in NEGATION_WORDS)
    double_neg = sum(1 for p in DOUBLE_NEG_PATTERNS if p.search(text))
    sub_count = sum(1 for t in tokens if t in SUBORDINATE_MARKERS)

    # Syntactic depth proxy: clause count + subordinate markers + negation complexity
    depth_proxy = n_clauses + sub_count * 1.5 + double_neg * 2.0

    return {
        "n_clauses": n_clauses,
        "chars_per_clause": chars_per_clause,
        "negation_count": neg_count,
        "double_negation": double_neg,
        "subordinate_count": sub_count,
        "syntactic_depth_proxy": depth_proxy,
    }


def sun_readability(chars_per_clause, pct_advanced):
    """
    Adapted Sun Hanyin (孙汉银, 1993) Chinese readability formula.
    R = 0.553 × avg_chars_per_clause + 0.362 × pct_advanced_words + 1.234
    Higher R = harder to read.
    Coefficients from: 孙汉银 (1993) 中文可读性公式探讨, 语文研究.
    """
    return 0.553 * chars_per_clause + 0.362 * pct_advanced * 100 + 1.234
