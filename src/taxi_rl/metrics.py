"""Metric definitions and convergence detection.

Every metric required by the project brief is computed here from the per-episode
training logs and/or the evaluation rollouts, with an explicit operational
definition so the report can state precisely what each number means.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing moving average with a partial-window warm-up (same length as ``x``).

    Vectorised via a prefix sum so it is cheap to call on 100k-length arrays many
    times during aggregation.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n == 0:
        return x
    csum = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, n + 1)
    lo = np.maximum(0, idx - window)
    return (csum[idx] - csum[lo]) / (idx - lo)


def convergence_from_curve(
    episodes_at: np.ndarray, values: np.ndarray, threshold: float = 7.0
) -> int:
    """Convergence episode from a periodic greedy-evaluation curve.

    Returns the episode number of the first evaluation point that reaches
    ``threshold`` and stays at/above it for the remainder of training (a
    *sustained* solve), or ``-1`` if never reached.
    """
    episodes_at = np.asarray(episodes_at)
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return -1
    above = values >= threshold
    if not above.any():
        return -1
    n = above.size
    idx = n - 1
    while idx > 0 and above[idx - 1]:
        idx -= 1
    if above[idx:].all():
        return int(episodes_at[idx])
    return -1


def first_threshold_crossing(
    episodes_at: np.ndarray, values: np.ndarray, threshold: float = 7.0
) -> int:
    """First evaluation episode whose greedy reward reaches ``threshold``."""
    episodes_at = np.asarray(episodes_at)
    values = np.asarray(values, dtype=np.float64)
    hits = np.flatnonzero(values >= threshold)
    return int(episodes_at[hits[0]]) if hits.size else -1


def robust_convergence_episode(
    episodes_at: np.ndarray, values: np.ndarray, threshold: float = 7.0,
    smooth_window: int = 5, tol: float = 0.5
) -> int:
    """Noise-robust convergence episode from a periodic greedy-evaluation curve.

    The periodic evaluations use only ~50 episodes each, so the optimal policy's
    ~7.9 mean reward occasionally samples below the threshold purely by chance.
    A naive "sustained above threshold" rule is therefore dominated by sampling
    noise.  We instead (1) smooth the curve over ``smooth_window`` evaluation
    points and (2) require the *smoothed* curve to first reach ``threshold`` and
    then stay within a ``tol`` band of it for the rest of training.
    """
    episodes_at = np.asarray(episodes_at)
    sm = moving_average(np.asarray(values, dtype=np.float64), smooth_window)
    above = sm >= threshold
    if not above.any():
        return -1
    band = sm >= (threshold - tol)
    idx = band.size - 1
    while idx > 0 and band[idx - 1]:
        idx -= 1
    hit = np.flatnonzero(above[idx:])
    return int(episodes_at[idx + hit[0]]) if hit.size else -1


def detect_convergence(
    rewards: np.ndarray, window: int = 100, threshold: float = 7.0
) -> int:
    """First episode at which the trailing ``window``-episode mean reward reaches
    ``threshold`` and never drops below it again.

    Returns the 1-based episode number, or ``-1`` if convergence is never reached.
    Requiring the curve to *stay* above the threshold avoids rewarding a single
    lucky window.
    """
    ma = moving_average(rewards, window)
    above = ma >= threshold
    if not above.any():
        return -1
    # Walk back from the end to find the start of the final contiguous run.
    n = above.size
    idx = n - 1
    while idx > 0 and above[idx - 1]:
        idx -= 1
    # ``idx`` is the start of the last contiguous "solved" run, but we want the
    # earliest episode from which it stays solved; ensure everything after is True.
    if above[idx:].all():
        return int(idx + 1)
    return -1


def episodes_to_threshold(
    rewards: np.ndarray, window: int = 100, threshold: float = 7.0
) -> int:
    """First episode whose trailing mean reaches ``threshold`` (sample efficiency)."""
    ma = moving_average(rewards, window)
    hits = np.flatnonzero(ma >= threshold)
    return int(hits[0] + 1) if hits.size else -1


def normalized_auc(rewards: np.ndarray, r_min: float = -200.0, r_max: float = 15.0) -> float:
    """Area under the (smoothed) reward curve, normalised to roughly [0, 1].

    A higher value means the agent accumulated good reward *earlier* in training,
    i.e. better sample efficiency / learning speed.
    """
    ma = moving_average(rewards, 100)
    clipped = np.clip(ma, r_min, r_max)
    return float((clipped.mean() - r_min) / (r_max - r_min))


def normalized_auc_curve(values: np.ndarray, r_min: float = -200.0,
                         r_max: float = 15.0) -> float:
    """Normalised area under an already-smoothed greedy-evaluation reward curve."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    clipped = np.clip(v, r_min, r_max)
    return float((clipped.mean() - r_min) / (r_max - r_min))


def policy_churn(snapshots: np.ndarray) -> np.ndarray:
    """Per-snapshot fraction of states whose greedy action changed since the
    previous snapshot.  ``snapshots`` has shape (n_snapshots, n_states)."""
    if snapshots is None or len(snapshots) < 2:
        return np.zeros(0)
    diffs = snapshots[1:] != snapshots[:-1]
    return diffs.mean(axis=1)


def training_summary(result: dict) -> dict:
    """Derive summary metrics from a single training run (one seed).

    ``result`` is the dict produced by :func:`taxi_rl.train.train_agent`.
    """
    rewards = np.asarray(result["episode_rewards"], dtype=np.float64)
    lengths = np.asarray(result["episode_lengths"], dtype=np.float64)
    successes = np.asarray(result["episode_successes"], dtype=np.float64)
    illegals = np.asarray(result["episode_illegals"], dtype=np.float64)
    window = result.get("convergence_window", 100)
    threshold = result.get("convergence_threshold", 7.0)
    tail = max(1, len(rewards) // 10)  # last 10% of training

    churn = policy_churn(np.asarray(result.get("policy_snapshots", [])))
    tail_churn = churn[-max(1, len(churn) // 4):] if churn.size else np.array([0.0])

    # Convergence / sample efficiency are measured on the greedy evaluation curve
    # (exploration-independent), falling back to the behaviour reward if absent.
    eval_ep = np.asarray(result.get("eval_curve_episodes", []))
    eval_r = np.asarray(result.get("eval_curve_reward", []))
    if eval_ep.size:
        # Robust to 50-episode sampling noise (smooth + tolerance band).
        conv_ep = robust_convergence_episode(eval_ep, eval_r, threshold)
        ep_to_thr = first_threshold_crossing(eval_ep, moving_average(eval_r, 3), threshold)
        auc = normalized_auc_curve(eval_r)
    else:
        conv_ep = detect_convergence(rewards, window, threshold)
        ep_to_thr = episodes_to_threshold(rewards, window, threshold)
        auc = normalized_auc(rewards)

    return {
        # Primary
        "train_avg_reward_tail": float(rewards[-tail:].mean()),
        "cumulative_reward": float(rewards.sum()),
        "train_success_rate": float(successes[-tail:].mean()),
        "train_avg_length_tail": float(lengths[-tail:].mean()),
        "training_time_s": float(result.get("training_time_s", np.nan)),
        "convergence_episode": conv_ep,
        "episodes_to_threshold": ep_to_thr,
        "total_env_steps": int(lengths.sum()),
        "normalized_auc": auc,
        # Secondary
        "train_illegal_mean": float(illegals.mean()),
        "train_illegal_total": float(illegals.sum()),
        "policy_stability": float(1.0 - tail_churn.mean()),  # 1 = perfectly stable
        "reward_variance_tail": float(rewards[-tail:].var()),
        "exploration_efficiency": float(successes.mean()),   # success AUC over training
    }


def evaluation_summary(eval_result: dict) -> dict:
    """Summarise a 1000-episode greedy evaluation for one seed."""
    rewards = np.asarray(eval_result["rewards"], dtype=np.float64)
    lengths = np.asarray(eval_result["lengths"], dtype=np.float64)
    successes = np.asarray(eval_result["successes"], dtype=np.float64)
    illegals = np.asarray(eval_result["illegals"], dtype=np.float64)
    return {
        "eval_avg_reward": float(rewards.mean()),
        "eval_reward_std": float(rewards.std(ddof=1)) if rewards.size > 1 else 0.0,
        "eval_median_reward": float(np.median(rewards)),
        "eval_min_reward": float(rewards.min()),
        "eval_max_reward": float(rewards.max()),
        "eval_avg_length": float(lengths.mean()),
        "eval_success_rate": float(successes.mean()),
        "eval_illegal_mean": float(illegals.mean()),
        "eval_runtime_s": float(eval_result.get("runtime_s", np.nan)),
    }
