"""Performance matrices, statistical tables and the ranking matrix.

Each table is written as both Markdown (for the report) and CSV (for reuse).
A small dependency-free Markdown formatter is used so we do not need ``tabulate``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .config import ALGO_LABELS, TABULAR_ALGORITHMS
from .io_utils import TABLES_DIR
from .statistics import describe, pairwise_comparisons


def df_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table without tabulate."""
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for idx, row in df.iterrows():
        cells = ([str(idx)] if index else []) + [str(v) for v in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write(df: pd.DataFrame, stem: str, index: bool = False) -> dict:
    md = df_to_markdown(df, index=index)
    (TABLES_DIR / f"{stem}.md").write_text(md, encoding="utf-8")
    df.to_csv(TABLES_DIR / f"{stem}.csv", index=index)
    return {"markdown": md, "df": df, "stem": stem}


def _order(agg: dict) -> list[str]:
    return [a for a in TABULAR_ALGORITHMS if a in agg] + \
           [a for a in agg if a not in TABULAR_ALGORITHMS]


# --------------------------------------------------------------------------- #
# 1. Performance matrix
# --------------------------------------------------------------------------- #
def performance_matrix(agg: dict) -> dict:
    rows = []
    for algo in _order(agg):
        a = agg[algo]
        tm = a["train_metrics"]
        conv = tm["convergence_episode"]
        conv = conv[conv > 0]
        rows.append({
            "Algorithm": a["label"],
            "Avg Reward": f"{a['eval_reward_per_seed'].mean():.2f} ± {a['eval_reward_per_seed'].std():.2f}",
            "Success Rate": f"{a['eval_success_per_seed'].mean()*100:.1f}%",
            "Avg Steps": f"{a['eval_length_per_seed'].mean():.2f}",
            "Training Time (s)": f"{tm['training_time_s'].mean():.1f}",
            "Convergence Episode": f"{conv.mean():.0f}" if conv.size else "—",
        })
    return _write(pd.DataFrame(rows), "table1_performance_matrix")


# --------------------------------------------------------------------------- #
# 2. Statistical matrix
# --------------------------------------------------------------------------- #
def statistical_matrix(agg: dict) -> dict:
    rows = []
    for algo in _order(agg):
        a = agg[algo]
        s = describe(a["eval_reward_per_seed"])
        rows.append({
            "Algorithm": a["label"],
            "Mean Reward": f"{s['mean']:.3f}",
            "Std Dev": f"{s['std']:.3f}",
            "Median": f"{s['median']:.3f}",
            "Max Reward": f"{s['max']:.3f}",
            "Min Reward": f"{s['min']:.3f}",
            "95% CI": f"[{s['ci_low']:.3f}, {s['ci_high']:.3f}]",
        })
    return _write(pd.DataFrame(rows), "table2_statistical_matrix")


# --------------------------------------------------------------------------- #
# 3. Ranking matrix (composite score)
# --------------------------------------------------------------------------- #
def ranking_matrix(agg: dict) -> dict:
    """Composite score combining four normalised criteria (equal weight):

    final reward (↑), success rate (↑), sample efficiency = 1/convergence (↑),
    and policy stability (↑).  Each criterion is min-max normalised to [0, 1]
    across the compared algorithms before averaging.
    """
    order = _order(agg)

    def conv_mean(a):
        v = a["train_metrics"]["convergence_episode"]
        v = v[v > 0]
        return v.mean() if v.size else np.nan

    reward = np.array([agg[a]["eval_reward_per_seed"].mean() for a in order])
    success = np.array([agg[a]["eval_success_per_seed"].mean() for a in order])
    conv = np.array([conv_mean(agg[a]) for a in order])
    sample_eff = np.where(np.isnan(conv), 0.0, 1.0 / np.where(conv > 0, conv, np.nan))
    sample_eff = np.nan_to_num(sample_eff, nan=0.0)
    stability = np.array([agg[a]["train_metrics"]["policy_stability"].mean() for a in order])

    def norm(x):
        x = np.asarray(x, dtype=float)
        rng = x.max() - x.min()
        return np.ones_like(x) if rng == 0 else (x - x.min()) / rng

    score = (norm(reward) + norm(success) + norm(sample_eff) + norm(stability)) / 4.0
    rank_order = np.argsort(-score)
    rows = []
    for rank, i in enumerate(rank_order, 1):
        rows.append({
            "Rank": rank,
            "Algorithm": agg[order[i]]["label"],
            "Score": f"{score[i]:.3f}",
            "Reward": f"{reward[i]:.2f}",
            "Success": f"{success[i]*100:.1f}%",
            "Conv. Episode": f"{conv[i]:.0f}" if not np.isnan(conv[i]) else "—",
            "Stability": f"{stability[i]:.3f}",
        })
    return _write(pd.DataFrame(rows), "table3_ranking_matrix")


# --------------------------------------------------------------------------- #
# 4. Action masking matrix
# --------------------------------------------------------------------------- #
def action_masking_matrix(no_mask: dict, mask: dict) -> dict:
    rows = []
    for algo in _order(no_mask):
        for cond, agg in [("No", no_mask), ("Yes", mask)]:
            if algo not in agg:
                continue
            a = agg[algo]
            rows.append({
                "Algorithm": a["label"],
                "Masking": cond,
                "Avg Reward": f"{a['eval_reward_per_seed'].mean():.2f}",
                "Success Rate": f"{a['eval_success_per_seed'].mean()*100:.1f}%",
                "Illegal Actions (train/ep)": f"{a['train_metrics']['train_illegal_mean'].mean():.3f}",
                "Conv. Episode": _conv_str(a),
            })
    return _write(pd.DataFrame(rows), "table4_action_masking_matrix")


def _conv_str(a) -> str:
    v = a["train_metrics"]["convergence_episode"]
    v = v[v > 0]
    return f"{v.mean():.0f}" if v.size else "—"


# --------------------------------------------------------------------------- #
# 5. Significance tests
# --------------------------------------------------------------------------- #
def _metric_series(a: dict, metric_key: str) -> np.ndarray:
    """Pull a per-seed metric from either the top-level agg or its train_metrics."""
    if metric_key in a:
        return np.asarray(a[metric_key], dtype=np.float64)
    return np.asarray(a["train_metrics"][metric_key], dtype=np.float64)


def significance_table(agg: dict, metric_key: str = "eval_reward_per_seed",
                       stem: str = "table5_significance") -> dict:
    groups = {agg[a]["label"]: _metric_series(agg[a], metric_key) for a in _order(agg)}
    comps = pairwise_comparisons(groups)
    rows = []
    for c in comps:
        rows.append({
            "Comparison": f"{c['group_a']} vs {c['group_b']}",
            "Mean Δ": f"{c['mean_diff']:.3f}",
            "t-stat": f"{c['t_stat']:.3f}",
            "t p-value": f"{c['t_pvalue']:.3g}",
            "Wilcoxon p": f"{c['wilcoxon_pvalue']:.3g}",
            "Cohen's d": f"{c['cohens_d']:.3f}",
            "Effect": c["effect"],
            "Sig. (p<.05)": "Yes" if c["significant_p05"] else "No",
        })
    return _write(pd.DataFrame(rows), stem)


def generate_all_tables(main_agg: dict, mask_agg: dict | None = None) -> dict:
    out = {
        "performance": performance_matrix(main_agg),
        "statistical": statistical_matrix(main_agg),
        "ranking": ranking_matrix(main_agg),
        "significance": significance_table(main_agg),
        "significance_conv": significance_table(
            main_agg, metric_key="convergence_episode",
            stem="table5b_significance_convergence"),
    }
    if mask_agg:
        out["masking"] = action_masking_matrix(main_agg, mask_agg)
    return out
