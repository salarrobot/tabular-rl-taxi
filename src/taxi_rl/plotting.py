"""Publication-quality figures for the Taxi-RL benchmark.

Each function saves one figure into ``figures/`` and returns its path.  The
``generate_all`` orchestrator produces the full set (20+ figures) from the
aggregated results.  Figures use a consistent, colour-blind-friendly style.
"""

from __future__ import annotations

import pathlib
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np

from .config import ALGO_COLORS, ALGO_LABELS, TABULAR_ALGORITHMS
from .io_utils import FIGURES_DIR
from .metrics import robust_convergence_episode

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "figure.facecolor": "white",
    "savefig.bbox": "tight",
})

SOLVE_THRESHOLD = 7.0


def _save(fig, name: str) -> pathlib.Path:
    path = FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _band(ax, x, mean, std, color, label):
    ax.plot(x, mean, color=color, label=label, lw=1.8)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, lw=0)


def _order(agg: dict) -> list[str]:
    return [a for a in TABULAR_ALGORITHMS if a in agg] + \
           [a for a in agg if a not in TABULAR_ALGORITHMS]


# --------------------------------------------------------------------------- #
# 1-5  Learning curves
# --------------------------------------------------------------------------- #
def fig_episode_reward_raw(agg: dict, name="fig01_episode_reward_raw.png"):
    """Raw vs smoothed behaviour reward for a representative algorithm."""
    algo = "q_learning" if "q_learning" in agg else _order(agg)[0]
    a = agg[algo]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(a["raw_reward_episodes"], a["raw_reward_seed0"], color="#BBBBBB",
            lw=0.6, alpha=0.8, label="Raw episode reward (seed 0)")
    ax.plot(a["curve_episodes"], a["reward_mean"], color=a["color"], lw=2.0,
            label="Moving average (window=200)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode reward")
    ax.set_title(f"Episode Reward vs Episode — {a['label']}")
    ax.legend(loc="lower right")
    return _save(fig, name)


def fig_moving_avg_reward(agg: dict, name="fig02_moving_avg_reward.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo in _order(agg):
        a = agg[algo]
        _band(ax, a["curve_episodes"], a["reward_mean"], a["reward_std"],
              a["color"], a["label"])
    ax.axhline(SOLVE_THRESHOLD, ls="--", color="grey", lw=1, alpha=0.7,
               label=f"Solved threshold (+{SOLVE_THRESHOLD:.0f})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Moving-average reward (window=200)")
    ax.set_title("Behaviour Reward vs Episode (mean ± std over seeds)")
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, name)


def fig_success_rate(agg: dict, name="fig03_success_rate.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo in _order(agg):
        a = agg[algo]
        _band(ax, a["curve_episodes"], a["success_mean"], a["success_std"],
              a["color"], a["label"])
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success rate (behaviour, window=200)")
    ax.set_title("Success Rate vs Episode")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, name)


def fig_episode_length(agg: dict, name="fig04_episode_length.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo in _order(agg):
        a = agg[algo]
        _band(ax, a["curve_episodes"], a["length_mean"], a["length_std"],
              a["color"], a["label"])
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode length (steps, window=200)")
    ax.set_title("Episode Length vs Episode")
    ax.legend(loc="upper right", fontsize=9)
    return _save(fig, name)


def fig_epsilon(agg: dict, name="fig05_epsilon.png"):
    fig, ax = plt.subplots(figsize=(8, 4.0))
    algo = _order(agg)[0]
    a = agg[algo]
    ax.plot(a["curve_episodes"], a["epsilon"], color="#444444", lw=2)
    ax.axhline(0.01, ls=":", color="red", lw=1, label="ε_min = 0.01")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Exploration rate ε")
    ax.set_title("Epsilon Decay Schedule (ε_decay = 0.99995 / episode)")
    ax.legend(loc="upper right")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 6-8  Convergence analysis (greedy evaluation curves)
# --------------------------------------------------------------------------- #
def fig_reward_convergence(agg: dict, name="fig06_reward_convergence.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo in _order(agg):
        a = agg[algo]
        x = a["geval_episodes"]
        _band(ax, x, a["geval_reward_mean"], a["geval_reward_std"],
              a["color"], a["label"])
        conv = robust_convergence_episode(x, a["geval_reward_mean"], SOLVE_THRESHOLD)
        if conv > 0:
            ax.axvline(conv, color=a["color"], ls=":", lw=1, alpha=0.6)
    ax.axhline(SOLVE_THRESHOLD, ls="--", color="grey", lw=1, alpha=0.7)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Greedy evaluation reward")
    ax.set_title("Reward Convergence (greedy policy, exploration off)")
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, name)


def fig_success_convergence(agg: dict, name="fig07_success_convergence.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo in _order(agg):
        a = agg[algo]
        _band(ax, a["geval_episodes"], a["geval_success_mean"],
              a["geval_success_std"], a["color"], a["label"])
    ax.set_xlabel("Episode")
    ax.set_ylabel("Greedy success rate")
    ax.set_title("Success-Rate Convergence (greedy policy)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, name)


def fig_stability(agg: dict, name="fig08_learning_stability.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo in _order(agg):
        a = agg[algo]
        if a["churn_episodes"].size:
            ax.plot(a["churn_episodes"], a["churn_mean"], color=a["color"],
                    lw=1.8, label=a["label"])
            ax.fill_between(a["churn_episodes"],
                            a["churn_mean"] - a["churn_std"],
                            a["churn_mean"] + a["churn_std"],
                            color=a["color"], alpha=0.15, lw=0)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Greedy-policy churn (fraction of states changed)")
    ax.set_title("Learning Stability (policy change between snapshots)")
    ax.legend(loc="upper right", fontsize=9)
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 9-14  Algorithm comparison bar charts
# --------------------------------------------------------------------------- #
def _bar(agg, value_fn, ylabel, title, name, fmt="{:.2f}", err_fn=None,
         lower_better=False):
    order = _order(agg)
    labels = [agg[a]["label"] for a in order]
    colors = [agg[a]["color"] for a in order]
    vals = np.array([value_fn(agg[a]) for a in order])
    errs = np.array([err_fn(agg[a]) for a in order]) if err_fn else None
    plot_vals = np.nan_to_num(vals, nan=0.0)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(labels, plot_vals, color=colors, yerr=errs, capsize=5,
                  edgecolor="black", lw=0.6, alpha=0.9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=12)
    finite = plot_vals[np.isfinite(plot_vals)]
    span = (finite.max() - min(finite.min(), 0)) if finite.size else 1.0
    pad = span * 0.02 + 1e-9
    for b, v in zip(bars, vals):
        label = "—" if not np.isfinite(v) else fmt.format(v)
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + (pad if h >= 0 else -pad),
                label, ha="center", va="bottom" if h >= 0 else "top", fontsize=9)
    return _save(fig, name)


def fig_final_reward(agg, name="fig09_final_reward.png"):
    return _bar(agg, lambda a: a["eval_reward_per_seed"].mean(),
                "Evaluation reward", "Final Average Reward (greedy, 1000 eps)",
                name, fmt="{:.2f}",
                err_fn=lambda a: a["eval_reward_per_seed"].std())


def fig_final_success(agg, name="fig10_final_success.png"):
    return _bar(agg, lambda a: a["eval_success_per_seed"].mean() * 100,
                "Success rate (%)", "Final Success Rate (greedy, 1000 eps)",
                name, fmt="{:.1f}%",
                err_fn=lambda a: a["eval_success_per_seed"].std() * 100)


def fig_avg_length(agg, name="fig11_avg_length.png"):
    return _bar(agg, lambda a: a["eval_length_per_seed"].mean(),
                "Average episode length (steps)", "Average Episode Length (greedy)",
                name, fmt="{:.1f}",
                err_fn=lambda a: a["eval_length_per_seed"].std())


def fig_training_time(agg, name="fig12_training_time.png"):
    return _bar(agg, lambda a: a["train_metrics"]["training_time_s"].mean(),
                "Training time (s)", "Training Time per Run", name, fmt="{:.0f}s",
                err_fn=lambda a: a["train_metrics"]["training_time_s"].std())


def fig_sample_efficiency(agg, name="fig13_sample_efficiency.png"):
    def ep_to_thr(a):
        v = a["train_metrics"]["episodes_to_threshold"]
        v = v[v > 0]
        return v.mean() if v.size else np.nan
    return _bar(agg, ep_to_thr, "Episodes to reach +7 (greedy)",
                "Sample Efficiency (episodes to solve)", name, fmt="{:.0f}")


def fig_convergence_speed(agg, name="fig14_convergence_speed.png"):
    def conv(a):
        v = a["train_metrics"]["convergence_episode"]
        v = v[v > 0]
        return v.mean() if v.size else np.nan
    return _bar(agg, conv, "Convergence episode (sustained +7)",
                "Convergence Speed", name, fmt="{:.0f}")


# --------------------------------------------------------------------------- #
# 15-18  Statistical visualisations
# --------------------------------------------------------------------------- #
def fig_reward_histograms(agg, name="fig15_reward_histograms.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(-50, 16, 60)
    for algo in _order(agg):
        a = agg[algo]
        ax.hist(a["eval_reward_all"], bins=bins, density=True, histtype="stepfilled",
                alpha=0.35, color=a["color"], label=a["label"])
        ax.hist(a["eval_reward_all"], bins=bins, density=True, histtype="step",
                color=a["color"], lw=1.5)
    ax.set_xlabel("Evaluation episode reward")
    ax.set_ylabel("Density")
    ax.set_title("Evaluation Reward Distributions (all seeds pooled)")
    ax.legend(loc="upper left", fontsize=9)
    return _save(fig, name)


def fig_reward_boxplots(agg, name="fig16_reward_boxplots.png"):
    order = _order(agg)
    data = [agg[a]["eval_reward_per_seed"] for a in order]
    labels = [agg[a]["label"] for a in order]
    colors = [agg[a]["color"] for a in order]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True,
                    medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    for i, d in enumerate(data, 1):
        ax.scatter(np.full_like(d, i) + np.random.uniform(-0.08, 0.08, d.size), d,
                   color="black", s=12, zorder=3, alpha=0.6)
    ax.set_ylabel("Per-seed mean evaluation reward")
    ax.set_title("Boxplot of Final Rewards (per-seed means)")
    ax.tick_params(axis="x", rotation=12)
    return _save(fig, name)


def fig_confidence_intervals(agg, name="fig17_confidence_intervals.png"):
    from .statistics import describe
    order = _order(agg)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, algo in enumerate(order):
        a = agg[algo]
        st = describe(a["eval_reward_per_seed"])
        ax.errorbar(st["mean"], i, xerr=st["ci_half_width"], fmt="o",
                    color=a["color"], capsize=6, ms=9, lw=2)
        ax.text(st["mean"], i + 0.12, f"{st['mean']:.2f}", ha="center", fontsize=9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([agg[a]["label"] for a in order])
    ax.set_xlabel("Mean evaluation reward (95% CI)")
    ax.set_title("Mean Evaluation Reward with 95% Confidence Intervals")
    ax.invert_yaxis()
    return _save(fig, name)


def fig_error_bar_multi(agg, name="fig18_error_bar_multi.png"):
    """Error-bar comparison across several normalised metrics."""
    order = _order(agg)
    metrics = [
        ("Reward", lambda a: a["eval_reward_per_seed"], False),
        ("Success %", lambda a: a["eval_success_per_seed"] * 100, False),
        ("Steps", lambda a: a["eval_length_per_seed"], True),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 4.2))
    for ax, (title, fn, lower) in zip(axes, metrics):
        means = [fn(agg[a]).mean() for a in order]
        stds = [fn(agg[a]).std() for a in order]
        colors = [agg[a]["color"] for a in order]
        ax.bar([agg[a]["label"] for a in order], means, yerr=stds, capsize=4,
               color=colors, edgecolor="black", lw=0.5, alpha=0.9)
        ax.set_title(title + ("  (lower better)" if lower else ""))
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    fig.suptitle("Error-Bar Performance Comparison (mean ± std over seeds)",
                 fontweight="bold")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 19-20  Action masking analysis
# --------------------------------------------------------------------------- #
def fig_masking_learning(no_mask: dict, mask: dict, algo="q_learning",
                         name="fig19_masking_learning.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cond, agg, color, ls in [("Without masking", no_mask, "#D55E00", "-"),
                                 ("With masking", mask, "#0173B2", "-")]:
        if algo not in agg:
            continue
        a = agg[algo]
        ax.plot(a["geval_episodes"], a["geval_reward_mean"], color=color, ls=ls,
                lw=2, label=cond)
        ax.fill_between(a["geval_episodes"],
                        a["geval_reward_mean"] - a["geval_reward_std"],
                        a["geval_reward_mean"] + a["geval_reward_std"],
                        color=color, alpha=0.18, lw=0)
    ax.axhline(SOLVE_THRESHOLD, ls="--", color="grey", lw=1, alpha=0.7)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Greedy evaluation reward")
    ax.set_title(f"Action Masking — Learning Curves ({ALGO_LABELS.get(algo, algo)})")
    ax.legend(loc="lower right")
    return _save(fig, name)


def fig_masking_illegal(no_mask: dict, mask: dict, name="fig20_masking_illegal.png"):
    order = [a for a in TABULAR_ALGORITHMS if a in no_mask]
    labels = [ALGO_LABELS.get(a, a) for a in order]
    x = np.arange(len(order))
    w = 0.38
    nm = [no_mask[a]["train_metrics"]["train_illegal_mean"].mean() for a in order]
    mm = [mask[a]["train_metrics"]["train_illegal_mean"].mean() if a in mask else 0
          for a in order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w/2, nm, w, label="Without masking", color="#D55E00",
           edgecolor="black", lw=0.5)
    ax.bar(x + w/2, mm, w, label="With masking", color="#0173B2",
           edgecolor="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylabel("Mean illegal actions per training episode")
    ax.set_title("Illegal Action Frequency: With vs Without Masking")
    ax.legend()
    for xi, v in zip(x - w/2, nm):
        ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    for xi, v in zip(x + w/2, mm):
        ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# Extra: dashboard + hyperparameter ablation curves
# --------------------------------------------------------------------------- #
def fig_summary_dashboard(agg, name="fig21_summary_dashboard.png"):
    order = _order(agg)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    # reward convergence
    ax = axes[0, 0]
    for algo in order:
        a = agg[algo]
        ax.plot(a["geval_episodes"], a["geval_reward_mean"], color=a["color"], label=a["label"])
    ax.axhline(SOLVE_THRESHOLD, ls="--", color="grey", lw=1)
    ax.set_title("Greedy reward convergence"); ax.set_xlabel("Episode"); ax.legend(fontsize=8)
    # final reward bars
    ax = axes[0, 1]
    ax.bar([agg[a]["label"] for a in order],
           [agg[a]["eval_reward_per_seed"].mean() for a in order],
           yerr=[agg[a]["eval_reward_per_seed"].std() for a in order],
           color=[agg[a]["color"] for a in order], capsize=4, edgecolor="black", lw=0.5)
    ax.set_title("Final eval reward"); ax.tick_params(axis="x", rotation=20, labelsize=8)
    # success convergence
    ax = axes[1, 0]
    for algo in order:
        a = agg[algo]
        ax.plot(a["geval_episodes"], a["geval_success_mean"], color=a["color"], label=a["label"])
    ax.set_title("Greedy success rate"); ax.set_xlabel("Episode"); ax.set_ylim(0, 1.02)
    # boxplot
    ax = axes[1, 1]
    data = [agg[a]["eval_reward_per_seed"] for a in order]
    bp = ax.boxplot(data, tick_labels=[agg[a]["label"] for a in order], patch_artist=True)
    for patch, a in zip(bp["boxes"], order):
        patch.set_facecolor(agg[a]["color"]); patch.set_alpha(0.6)
    ax.set_title("Final reward distribution"); ax.tick_params(axis="x", rotation=20, labelsize=8)
    fig.suptitle("Taxi-RL Benchmark — Summary Dashboard", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def fig_ablation_curves(ablation: dict, param_label: str, name: str):
    """Plot greedy reward convergence for a hyperparameter sweep.

    ``ablation`` maps a value (str) -> aggregated dict for one algorithm.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(ablation)))
    for (val, a), color in zip(ablation.items(), cmap):
        ax.plot(a["geval_episodes"], a["geval_reward_mean"], color=color,
                lw=1.8, label=f"{param_label}={val}")
        ax.fill_between(a["geval_episodes"],
                        a["geval_reward_mean"] - a["geval_reward_std"],
                        a["geval_reward_mean"] + a["geval_reward_std"],
                        color=color, alpha=0.12, lw=0)
    ax.axhline(SOLVE_THRESHOLD, ls="--", color="grey", lw=1, alpha=0.7)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Greedy evaluation reward")
    ax.set_title(f"Hyperparameter Ablation — {param_label}")
    ax.legend(fontsize=9)
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def generate_all(main_agg: dict, mask_agg: Optional[dict] = None) -> list[pathlib.Path]:
    """Generate the full set of core figures from the main comparison aggregates."""
    paths = []
    paths.append(fig_episode_reward_raw(main_agg))
    paths.append(fig_moving_avg_reward(main_agg))
    paths.append(fig_success_rate(main_agg))
    paths.append(fig_episode_length(main_agg))
    paths.append(fig_epsilon(main_agg))
    paths.append(fig_reward_convergence(main_agg))
    paths.append(fig_success_convergence(main_agg))
    paths.append(fig_stability(main_agg))
    paths.append(fig_final_reward(main_agg))
    paths.append(fig_final_success(main_agg))
    paths.append(fig_avg_length(main_agg))
    paths.append(fig_training_time(main_agg))
    paths.append(fig_sample_efficiency(main_agg))
    paths.append(fig_convergence_speed(main_agg))
    paths.append(fig_reward_histograms(main_agg))
    paths.append(fig_reward_boxplots(main_agg))
    paths.append(fig_confidence_intervals(main_agg))
    paths.append(fig_error_bar_multi(main_agg))
    paths.append(fig_summary_dashboard(main_agg))
    if mask_agg:
        paths.append(fig_masking_learning(main_agg, mask_agg))
        paths.append(fig_masking_illegal(main_agg, mask_agg))
    return paths
