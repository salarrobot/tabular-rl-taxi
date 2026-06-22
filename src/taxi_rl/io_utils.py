"""Saving / loading runs and aggregating them across seeds for plots and tables."""

from __future__ import annotations

import json
import pathlib
from typing import Optional

import numpy as np

from .config import ALGO_COLORS, ALGO_LABELS
from .metrics import (
    evaluation_summary,
    moving_average,
    policy_churn,
    training_summary,
)

# Project directory layout -------------------------------------------------- #
ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"
MODELS_DIR = ROOT / "models"
DEMOS_DIR = ROOT / "demos"

for _d in (RESULTS_DIR, RUNS_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR, DEMOS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def run_key(experiment: str, algorithm: str, use_mask: bool, seed: int) -> str:
    return f"{experiment}__{algorithm}__mask{int(use_mask)}__seed{seed}"


def save_run(experiment: str, train_result: dict, eval_result: dict) -> pathlib.Path:
    """Persist one (train, eval) run to a compressed ``.npz`` file."""
    key = run_key(experiment, train_result["algorithm"],
                  train_result["use_action_mask"], train_result["seed"])
    path = RUNS_DIR / f"{key}.npz"
    np.savez_compressed(
        path,
        algorithm=train_result["algorithm"],
        seed=train_result["seed"],
        use_action_mask=train_result["use_action_mask"],
        episodes=train_result["episodes"],
        episode_rewards=train_result["episode_rewards"],
        episode_lengths=train_result["episode_lengths"],
        episode_successes=train_result["episode_successes"],
        episode_illegals=train_result["episode_illegals"],
        episode_epsilon=train_result["episode_epsilon"],
        eval_curve_episodes=train_result["eval_curve_episodes"],
        eval_curve_reward=train_result["eval_curve_reward"],
        eval_curve_length=train_result["eval_curve_length"],
        eval_curve_success=train_result["eval_curve_success"],
        policy_snapshots=train_result["policy_snapshots"],
        snapshot_episodes=train_result["snapshot_episodes"],
        training_time_s=train_result["training_time_s"],
        total_env_steps=train_result["total_env_steps"],
        convergence_window=train_result["convergence_window"],
        convergence_threshold=train_result["convergence_threshold"],
        q_table=train_result["q_table"],
        hp_json=json.dumps(train_result["hp"]),
        eval_rewards=eval_result["rewards"],
        eval_lengths=eval_result["lengths"],
        eval_successes=eval_result["successes"],
        eval_illegals=eval_result["illegals"],
        eval_runtime_s=eval_result["runtime_s"],
    )
    return path


def _load_run(path: pathlib.Path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def _run_to_summaries(d: dict) -> tuple[dict, dict]:
    train_like = {
        "algorithm": str(d["algorithm"]),
        "seed": int(d["seed"]),
        "episode_rewards": d["episode_rewards"],
        "episode_lengths": d["episode_lengths"],
        "episode_successes": d["episode_successes"],
        "episode_illegals": d["episode_illegals"],
        "policy_snapshots": d["policy_snapshots"],
        "eval_curve_episodes": d["eval_curve_episodes"],
        "eval_curve_reward": d["eval_curve_reward"],
        "eval_curve_success": d["eval_curve_success"],
        "training_time_s": float(d["training_time_s"]),
        "convergence_window": int(d["convergence_window"]),
        "convergence_threshold": float(d["convergence_threshold"]),
    }
    eval_like = {
        "rewards": d["eval_rewards"],
        "lengths": d["eval_lengths"],
        "successes": d["eval_successes"],
        "illegals": d["eval_illegals"],
        "runtime_s": float(d["eval_runtime_s"]),
    }
    return training_summary(train_like), evaluation_summary(eval_like)


def aggregate_experiment(
    experiment: str,
    algorithm: str,
    use_mask: bool,
    smoothing: int = 200,
    n_points: int = 1000,
) -> Optional[dict]:
    """Aggregate every seed of one (experiment, algorithm, mask) into curves and
    per-seed metric arrays ready for plotting and tabulation."""
    pattern = f"{experiment}__{algorithm}__mask{int(use_mask)}__seed*.npz"
    files = sorted(RUNS_DIR.glob(pattern))
    if not files:
        return None

    reward_curves, success_curves, length_curves, churn_curves = [], [], [], []
    geval_reward, geval_success, geval_length = [], [], []
    eval_reward_all = []
    eval_reward_mean, eval_success, eval_length, eval_illegal = [], [], [], []
    eval_reward_std, eval_runtime = [], []
    train_metrics: dict[str, list] = {}
    epsilon_curve = None
    churn_eps = None
    geval_eps = None
    episodes = None
    raw_reward_seed0 = None
    raw_reward_episodes = None

    for f in files:
        d = _load_run(f)
        episodes = int(d["episodes"])
        if raw_reward_seed0 is None:
            # Keep one seed's *unsmoothed* behaviour reward (thinned) to illustrate
            # the raw-vs-smoothed learning curve.
            thin = max(1, episodes // 3000)
            raw_reward_seed0 = d["episode_rewards"][::thin]
            raw_reward_episodes = np.arange(0, episodes, thin) + 1
        reward_curves.append(moving_average(d["episode_rewards"], smoothing))
        success_curves.append(moving_average(d["episode_successes"], smoothing))
        length_curves.append(moving_average(d["episode_lengths"], smoothing))
        churn = policy_churn(d["policy_snapshots"])
        churn_curves.append(churn)
        churn_eps = d["snapshot_episodes"][1:] if d["snapshot_episodes"].size > 1 else d["snapshot_episodes"]
        geval_reward.append(d["eval_curve_reward"])
        geval_success.append(d["eval_curve_success"])
        geval_length.append(d["eval_curve_length"])
        geval_eps = d["eval_curve_episodes"]
        if epsilon_curve is None:
            epsilon_curve = d["episode_epsilon"]

        ts, es = _run_to_summaries(d)
        for k, v in ts.items():
            train_metrics.setdefault(k, []).append(v)
        eval_reward_all.append(d["eval_rewards"])
        eval_reward_mean.append(es["eval_avg_reward"])
        eval_reward_std.append(es["eval_reward_std"])
        eval_success.append(es["eval_success_rate"])
        eval_length.append(es["eval_avg_length"])
        eval_illegal.append(es["eval_illegal_mean"])
        eval_runtime.append(es["eval_runtime_s"])

    # Downsample the per-episode curves to ~n_points for compact plotting.
    idx = np.linspace(0, episodes - 1, min(n_points, episodes)).astype(int)
    reward_stack = np.stack(reward_curves)[:, idx]
    success_stack = np.stack(success_curves)[:, idx]
    length_stack = np.stack(length_curves)[:, idx]
    churn_stack = np.stack(churn_curves) if len({c.size for c in churn_curves}) == 1 else None
    geval_ok = len({c.size for c in geval_reward}) == 1
    geval_reward_stack = np.stack(geval_reward) if geval_ok else None
    geval_success_stack = np.stack(geval_success) if geval_ok else None
    geval_length_stack = np.stack(geval_length) if geval_ok else None

    return {
        "experiment": experiment,
        "algorithm": algorithm,
        "use_mask": use_mask,
        "label": ALGO_LABELS.get(algorithm, algorithm),
        "color": ALGO_COLORS.get(algorithm, "#444444"),
        "n_seeds": len(files),
        "curve_episodes": idx + 1,
        "reward_mean": reward_stack.mean(0),
        "reward_std": reward_stack.std(0),
        "success_mean": success_stack.mean(0),
        "success_std": success_stack.std(0),
        "length_mean": length_stack.mean(0),
        "length_std": length_stack.std(0),
        "epsilon": epsilon_curve[idx],
        "raw_reward_seed0": raw_reward_seed0,
        "raw_reward_episodes": raw_reward_episodes,
        "churn_episodes": np.asarray(churn_eps) if churn_eps is not None else np.zeros(0),
        "churn_mean": churn_stack.mean(0) if churn_stack is not None else np.zeros(0),
        "churn_std": churn_stack.std(0) if churn_stack is not None else np.zeros(0),
        # Greedy evaluation curve (exploration-independent convergence signal)
        "geval_episodes": np.asarray(geval_eps) if geval_eps is not None else np.zeros(0),
        "geval_reward_mean": geval_reward_stack.mean(0) if geval_reward_stack is not None else np.zeros(0),
        "geval_reward_std": geval_reward_stack.std(0) if geval_reward_stack is not None else np.zeros(0),
        "geval_success_mean": geval_success_stack.mean(0) if geval_success_stack is not None else np.zeros(0),
        "geval_success_std": geval_success_stack.std(0) if geval_success_stack is not None else np.zeros(0),
        "geval_length_mean": geval_length_stack.mean(0) if geval_length_stack is not None else np.zeros(0),
        "eval_reward_all": np.concatenate(eval_reward_all),
        "eval_reward_per_seed": np.asarray(eval_reward_mean),
        "eval_reward_std_per_seed": np.asarray(eval_reward_std),
        "eval_success_per_seed": np.asarray(eval_success),
        "eval_length_per_seed": np.asarray(eval_length),
        "eval_illegal_per_seed": np.asarray(eval_illegal),
        "eval_runtime_per_seed": np.asarray(eval_runtime),
        "train_metrics": {k: np.asarray(v, dtype=np.float64) for k, v in train_metrics.items()},
    }


def aggregate_all(experiment: str, algorithms: list[str], use_mask: bool) -> dict:
    """Aggregate a list of algorithms for one experiment/mask condition."""
    out = {}
    for algo in algorithms:
        agg = aggregate_experiment(experiment, algo, use_mask)
        if agg is not None:
            out[algo] = agg
    return out
