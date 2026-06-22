"""Training harness for the tabular agents.

A single, unified episode loop drives all four tabular algorithms.  It always
pre-selects the next action (SARSA style) and passes it to ``agent.update``;
off-policy agents simply ignore it.  Crucially, the TD target treats *truncation*
(the 200-step time limit) differently from *termination* (successful delivery):
only true termination stops the bootstrap, while truncation still bootstraps.

Because the recommended epsilon schedule keeps exploration high for tens of
thousands of episodes, the *behaviour* reward is a poor convergence signal.  We
therefore periodically roll out the current **greedy** policy (exploration off)
to obtain a clean learning/convergence curve and a well-defined convergence
episode.  This evaluation overhead is excluded from the reported training time.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .agents import make_agent
from .config import N_ACTIONS, N_STATES, Hyperparameters
from .env_utils import get_action_mask, make_env


def _greedy_rollout(env, q_table, episodes, rng, use_action_mask):
    """Roll out the greedy policy of ``q_table`` for a few episodes (no learning)."""
    rewards = np.empty(episodes)
    lengths = np.empty(episodes)
    successes = np.empty(episodes)
    for ep in range(episodes):
        obs, info = env.reset()
        mask = get_action_mask(info) if use_action_mask else None
        total_r, length, terminated = 0.0, 0, False
        while True:
            q_row = q_table[obs]
            if mask is not None:
                valid = np.flatnonzero(mask)
                best = valid[np.flatnonzero(q_row[valid] == q_row[valid].max())]
            else:
                best = np.flatnonzero(q_row == q_row.max())
            action = int(best[0]) if best.size == 1 else int(rng.choice(best))
            obs, reward, terminated, truncated, info = env.step(action)
            mask = get_action_mask(info) if use_action_mask else None
            total_r += reward
            length += 1
            if terminated or truncated:
                break
        rewards[ep] = total_r
        lengths[ep] = length
        successes[ep] = 1.0 if terminated else 0.0
    return rewards.mean(), lengths.mean(), successes.mean()


def train_agent(
    algorithm: str,
    hp: Hyperparameters,
    episodes: int,
    seed: int,
    use_action_mask: bool = False,
    env_id: Optional[str] = None,
    max_episode_steps: int = 200,
    snapshot_every: int = 2_000,
    eval_every: int = 1_000,
    eval_episodes: int = 50,
    convergence_window: int = 100,
    convergence_threshold: float = 7.0,
    progress: bool = False,
) -> dict:
    """Train one agent for ``episodes`` episodes with a fixed seed.

    Returns per-episode logs, a periodic greedy-evaluation curve, greedy-policy
    snapshots (for the stability curve), the learned Q-table and run metadata.
    Fully reproducible given ``seed``.
    """
    make_kwargs = dict(render_mode=None, max_episode_steps=max_episode_steps)
    env = make_env(env_id, **make_kwargs) if env_id else make_env(**make_kwargs)
    eval_env = make_env(env_id, **make_kwargs) if env_id else make_env(**make_kwargs)
    eval_env.reset(seed=seed + 777)
    eval_rng = np.random.default_rng(seed + 12345)

    agent = make_agent(algorithm, hp, N_STATES, N_ACTIONS,
                       rng=np.random.default_rng(seed))
    env.action_space.seed(seed)

    ep_rewards = np.empty(episodes, dtype=np.float32)
    ep_lengths = np.empty(episodes, dtype=np.int32)
    ep_success = np.empty(episodes, dtype=np.int8)
    ep_illegal = np.empty(episodes, dtype=np.int16)
    ep_epsilon = np.empty(episodes, dtype=np.float32)
    snapshots: list[np.ndarray] = []
    snapshot_episodes: list[int] = []
    eval_episodes_at: list[int] = []
    eval_reward: list[float] = []
    eval_length: list[float] = []
    eval_success: list[float] = []

    iterator = range(episodes)
    if progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc=f"{algorithm} seed={seed} mask={use_action_mask}")

    eval_overhead = 0.0
    start = time.perf_counter()
    first_reset = True
    for ep in iterator:
        ep_epsilon[ep] = agent.epsilon
        if first_reset:
            obs, info = env.reset(seed=seed)
            first_reset = False
        else:
            obs, info = env.reset()
        mask = get_action_mask(info) if use_action_mask else None
        action = agent.select_action(obs, mask)

        total_r, length, illegal, terminated = 0.0, 0, 0, False
        while True:
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_mask = get_action_mask(info) if use_action_mask else None
            total_r += reward
            length += 1
            if reward == -10:
                illegal += 1

            next_action = None if (terminated or truncated) \
                else agent.select_action(next_obs, next_mask)

            # Bootstrap stops only on *true* termination, not time-limit truncation.
            agent.update(obs, action, reward, next_obs, terminated,
                         next_mask=next_mask, next_action=next_action)
            if agent.decay_per == "step":
                agent.decay_epsilon("step")

            obs, mask, action = next_obs, next_mask, next_action
            if terminated or truncated:
                break

        agent.decay_epsilon("episode")
        ep_rewards[ep] = total_r
        ep_lengths[ep] = length
        ep_success[ep] = 1 if terminated else 0
        ep_illegal[ep] = illegal

        # Periodic greedy evaluation (excluded from training-time accounting).
        if (ep + 1) % eval_every == 0 or (ep + 1) == episodes:
            t_eval = time.perf_counter()
            gr, gl, gs = _greedy_rollout(eval_env, agent.greedy_table(),
                                         eval_episodes, eval_rng, use_action_mask)
            eval_overhead += time.perf_counter() - t_eval
            eval_episodes_at.append(ep + 1)
            eval_reward.append(gr)
            eval_length.append(gl)
            eval_success.append(gs)

        if (ep + 1) % snapshot_every == 0 or (ep + 1) == episodes:
            snapshots.append(agent.greedy_policy().astype(np.int8))
            snapshot_episodes.append(ep + 1)

    train_time = time.perf_counter() - start - eval_overhead
    env.close()
    eval_env.close()

    return {
        "algorithm": algorithm,
        "seed": seed,
        "use_action_mask": use_action_mask,
        "episodes": episodes,
        "hp": hp.as_dict(),
        "episode_rewards": ep_rewards,
        "episode_lengths": ep_lengths,
        "episode_successes": ep_success,
        "episode_illegals": ep_illegal,
        "episode_epsilon": ep_epsilon,
        "eval_curve_episodes": np.asarray(eval_episodes_at, dtype=np.int32),
        "eval_curve_reward": np.asarray(eval_reward, dtype=np.float32),
        "eval_curve_length": np.asarray(eval_length, dtype=np.float32),
        "eval_curve_success": np.asarray(eval_success, dtype=np.float32),
        "policy_snapshots": np.asarray(snapshots, dtype=np.int8),
        "snapshot_episodes": np.asarray(snapshot_episodes, dtype=np.int32),
        "q_table": agent.greedy_table().astype(np.float32),
        "training_time_s": train_time,
        "total_env_steps": int(ep_lengths.sum()),
        "convergence_window": convergence_window,
        "convergence_threshold": convergence_threshold,
    }
