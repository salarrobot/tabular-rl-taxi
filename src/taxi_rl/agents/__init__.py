"""Agent registry and factory."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import TabularAgent
from .q_learning import QLearningAgent
from .double_q_learning import DoubleQLearningAgent
from .sarsa import SarsaAgent
from .expected_sarsa import ExpectedSarsaAgent

_TABULAR_REGISTRY = {
    "q_learning": QLearningAgent,
    "double_q_learning": DoubleQLearningAgent,
    "sarsa": SarsaAgent,
    "expected_sarsa": ExpectedSarsaAgent,
}


def make_agent(algorithm: str, hp, n_states: int, n_actions: int,
               rng: Optional[np.random.Generator] = None) -> TabularAgent:
    """Construct a tabular agent for ``algorithm`` from a Hyperparameters object."""
    if algorithm not in _TABULAR_REGISTRY:
        raise KeyError(
            f"Unknown tabular algorithm '{algorithm}'. "
            f"Available: {sorted(_TABULAR_REGISTRY)}"
        )
    cls = _TABULAR_REGISTRY[algorithm]
    return cls(
        n_states=n_states,
        n_actions=n_actions,
        alpha=hp.alpha,
        gamma=hp.gamma,
        epsilon_start=hp.epsilon_start,
        epsilon_min=hp.epsilon_min,
        epsilon_decay=hp.epsilon_decay,
        decay_per=hp.decay_per,
        optimistic_init=hp.optimistic_init,
        rng=rng,
    )


__all__ = [
    "TabularAgent",
    "QLearningAgent",
    "DoubleQLearningAgent",
    "SarsaAgent",
    "ExpectedSarsaAgent",
    "make_agent",
]
