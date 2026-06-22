"""Environment construction and action-masking helpers for Taxi."""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np

from .config import ENV_ID, ENV_ID_FALLBACK, MAX_EPISODE_STEPS


def make_env(
    env_id: str = ENV_ID,
    render_mode: Optional[str] = None,
    max_episode_steps: int = MAX_EPISODE_STEPS,
) -> gym.Env:
    """Create a Taxi environment.

    The Gymnasium passive env checker is disabled for speed (it validates every
    step and roughly halves throughput, which matters across millions of steps).
    The ``TimeLimit`` wrapper is retained so episodes truncate at
    ``max_episode_steps``.  Falls back to the deprecated v3 id if v4 is missing.
    """
    kwargs = dict(render_mode=render_mode, max_episode_steps=max_episode_steps)
    try:
        return gym.make(env_id, disable_env_checker=True, **kwargs)
    except gym.error.Error:
        return gym.make(ENV_ID_FALLBACK, disable_env_checker=True, **kwargs)


def get_action_mask(info: dict) -> Optional[np.ndarray]:
    """Extract the boolean action mask from a Gymnasium ``info`` dict.

    Returns ``None`` if no mask is present.  The Taxi mask is a length-6 array of
    {0,1}: movement actions are 1 when they do not run into a wall/boundary, and
    pickup/drop-off are 1 only when legal at the current state.
    """
    mask = info.get("action_mask")
    if mask is None:
        return None
    return np.asarray(mask, dtype=np.int8)


def is_illegal_action(reward: float) -> bool:
    """An illegal pickup/drop-off in Taxi is the unique source of the -10 reward."""
    return reward == -10


def decode_state(env: gym.Env, state: int) -> tuple[int, int, int, int]:
    """Decode a Taxi state into (taxi_row, taxi_col, passenger_idx, destination_idx)."""
    return tuple(env.unwrapped.decode(state))  # type: ignore[return-value]
