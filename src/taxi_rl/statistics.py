"""Statistical analysis utilities.

All tests operate on the per-seed evaluation means (one scalar per seed), which
are the independent samples in this study (>= 10 seeds per algorithm).
"""

from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np
from scipy import stats


def describe(samples: Iterable[float], confidence: float = 0.95) -> dict:
    """Descriptive statistics with a t-based confidence interval for the mean."""
    x = np.asarray(list(samples), dtype=np.float64)
    n = x.size
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        sem = std / np.sqrt(n)
        h = sem * stats.t.ppf(0.5 + confidence / 2.0, df=n - 1)
    else:
        h = 0.0
    return {
        "n": int(n),
        "mean": mean,
        "median": float(np.median(x)),
        "std": std,
        "min": float(x.min()) if n else float("nan"),
        "max": float(x.max()) if n else float("nan"),
        "ci_low": mean - h,
        "ci_high": mean + h,
        "ci_half_width": float(h),
    }


def cohens_d(a: Iterable[float], b: Iterable[float]) -> float:
    """Cohen's d effect size using the pooled standard deviation."""
    a = np.asarray(list(a), dtype=np.float64)
    b = np.asarray(list(b), dtype=np.float64)
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return float("nan")
    pooled_var = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    pooled_sd = np.sqrt(pooled_var)
    if pooled_sd == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled_sd)


def effect_size_label(d: float) -> str:
    ad = abs(d)
    if np.isnan(d):
        return "n/a"
    if ad < 0.2:
        return "negligible"
    if ad < 0.5:
        return "small"
    if ad < 0.8:
        return "medium"
    return "large"


def compare_pair(a: Iterable[float], b: Iterable[float]) -> dict:
    """Independent (Welch) t-test, Wilcoxon rank-sum test and Cohen's d for two
    groups of per-seed metrics."""
    a = np.asarray(list(a), dtype=np.float64)
    b = np.asarray(list(b), dtype=np.float64)
    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
    try:
        w_stat, w_p = stats.ranksums(a, b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    d = cohens_d(a, b)
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(a.mean() - b.mean()),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pvalue": float(w_p),
        "cohens_d": d,
        "effect": effect_size_label(d),
        "significant_p05": bool(t_p < 0.05),
    }


def pairwise_comparisons(groups: dict[str, Iterable[float]]) -> list[dict]:
    """Run :func:`compare_pair` over every unordered pair of named groups."""
    rows = []
    for name_a, name_b in itertools.combinations(groups, 2):
        res = compare_pair(groups[name_a], groups[name_b])
        res["group_a"] = name_a
        res["group_b"] = name_b
        rows.append(res)
    return rows
