"""Central configuration for the Taxi-RL benchmark.

All experiment defaults live here so that the recommended hyperparameters and the
experimental scale are documented in one place and are easy to override.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
# Gymnasium deprecated ``Taxi-v3`` in v1.x in favour of ``Taxi-v4``.  The two
# share an identical MDP: 500 discrete states, 6 discrete actions and the reward
# structure {+20 delivery, -1 per step, -10 illegal pickup/drop-off}.  We use
# v4 (the supported id) and fall back to v3 only on very old Gymnasium versions.
ENV_ID = "Taxi-v4"
ENV_ID_FALLBACK = "Taxi-v3"
N_STATES = 500
N_ACTIONS = 6
MAX_EPISODE_STEPS = 200

ACTION_NAMES = ["South", "North", "East", "West", "Pickup", "Dropoff"]

# The four tabular algorithms that form the core benchmark.
TABULAR_ALGORITHMS = ["q_learning", "double_q_learning", "sarsa", "expected_sarsa"]

ALGO_LABELS = {
    "q_learning": "Q-Learning",
    "double_q_learning": "Double Q-Learning",
    "sarsa": "SARSA",
    "expected_sarsa": "Expected SARSA",
    "dqn": "DQN",
}


@dataclass
class Hyperparameters:
    """Learning hyperparameters shared by the tabular agents."""

    alpha: float = 0.1            # learning rate
    gamma: float = 0.99           # discount factor
    epsilon_start: float = 1.0    # initial exploration rate
    epsilon_min: float = 0.01     # floor exploration rate
    epsilon_decay: float = 0.99995  # multiplicative decay (applied per episode)
    decay_per: str = "episode"    # {"episode", "step"} - when decay is applied
    optimistic_init: float = 0.0  # initial Q value (0.0 = neutral)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExperimentConfig:
    """A single experiment specification (one algorithm, one scale)."""

    algorithm: str = "q_learning"
    hp: Hyperparameters = field(default_factory=Hyperparameters)
    episodes: int = 100_000
    seeds: tuple[int, ...] = tuple(range(10))
    use_action_mask: bool = False
    env_id: str = ENV_ID
    max_episode_steps: int = MAX_EPISODE_STEPS

    # Evaluation protocol
    eval_episodes: int = 1_000

    # Logging cadence: snapshot the greedy policy every ``snapshot_every`` episodes
    # for the policy-stability curve.
    snapshot_every: int = 2_000

    # Convergence: a 100-episode moving-average reward at/above this threshold is
    # considered "solved" (the classic Taxi solved threshold).
    convergence_window: int = 100
    convergence_threshold: float = 7.0

    def label(self) -> str:
        return ALGO_LABELS.get(self.algorithm, self.algorithm)


# --------------------------------------------------------------------------- #
# Scale presets
# --------------------------------------------------------------------------- #
# FULL matches the project specification (>=100k episodes, >=10 seeds).
# QUICK / SMOKE are used for development, benchmarking and CI.
SCALE_PRESETS = {
    "full": dict(episodes=100_000, seeds=tuple(range(10))),
    "medium": dict(episodes=30_000, seeds=tuple(range(10))),
    "quick": dict(episodes=5_000, seeds=tuple(range(5))),
    "smoke": dict(episodes=500, seeds=(0, 1)),
}


def recommended_hp() -> Hyperparameters:
    """The recommended hyperparameters from the project brief."""
    return Hyperparameters(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.99995,
        decay_per="episode",
    )


# Ablation grids -------------------------------------------------------------- #
ABLATION_LEARNING_RATES = [0.01, 0.05, 0.1, 0.3, 0.5]
ABLATION_GAMMAS = [0.90, 0.95, 0.99, 0.999]
ABLATION_EPS_DECAYS = [0.9999, 0.99995, 0.99998]  # fast / medium / slow

# Seaborn/matplotlib colour palette keyed by algorithm (colour-blind friendly).
ALGO_COLORS = {
    "q_learning": "#0173B2",
    "double_q_learning": "#DE8F05",
    "sarsa": "#029E73",
    "expected_sarsa": "#CC78BC",
    "dqn": "#D55E00",
}
