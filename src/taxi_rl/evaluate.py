"""Greedy evaluation protocol.

After training, exploration is disabled and the *greedy* policy implied by a
learned Q-table is rolled out for a fixed number of episodes (1000 by default).
Evaluating directly from the Q-table keeps the protocol identical for every
algorithm, including DQN (whose ``greedy_table`` evaluates the network on all
states).
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .env_utils import get_action_mask, make_env


def _greedy_action(q_row: np.ndarray, mask: Optional[np.ndarray],
                   rng: np.random.Generator) -> int:
    if mask is not None:
        valid = np.flatnonzero(mask)
        qv = q_row[valid]
        best = valid[np.flatnonzero(qv == qv.max())]
    else:
        best = np.flatnonzero(q_row == q_row.max())
    return int(best[0]) if best.size == 1 else int(rng.choice(best))


def evaluate_policy(
    q_table: np.ndarray,
    episodes: int = 1_000,
    seed: int = 0,
    use_action_mask: bool = False,
    env_id: Optional[str] = None,
    max_episode_steps: int = 200,
) -> dict:
    """Roll out the greedy policy of ``q_table`` for ``episodes`` episodes."""
    env = make_env(env_id, render_mode=None, max_episode_steps=max_episode_steps) \
        if env_id else make_env(render_mode=None, max_episode_steps=max_episode_steps)
    rng = np.random.default_rng(10_000 + seed)  # distinct stream from training

    rewards = np.empty(episodes, dtype=np.float32)
    lengths = np.empty(episodes, dtype=np.int32)
    successes = np.empty(episodes, dtype=np.int8)
    illegals = np.empty(episodes, dtype=np.int16)

    start = time.perf_counter()
    first = True
    for ep in range(episodes):
        if first:
            obs, info = env.reset(seed=seed + 50_000)
            first = False
        else:
            obs, info = env.reset()
        mask = get_action_mask(info) if use_action_mask else None
        total_r, length, illegal, terminated = 0.0, 0, 0, False
        while True:
            action = _greedy_action(q_table[obs], mask, rng)
            obs, reward, terminated, truncated, info = env.step(action)
            mask = get_action_mask(info) if use_action_mask else None
            total_r += reward
            length += 1
            if reward == -10:
                illegal += 1
            if terminated or truncated:
                break
        rewards[ep] = total_r
        lengths[ep] = length
        successes[ep] = 1 if terminated else 0
        illegals[ep] = illegal
    runtime = time.perf_counter() - start
    env.close()

    return {
        "rewards": rewards,
        "lengths": lengths,
        "successes": successes,
        "illegals": illegals,
        "runtime_s": runtime,
        "episodes": episodes,
        "seed": seed,
        "use_action_mask": use_action_mask,
    }
