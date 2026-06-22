"""Training driver for the optional DQN agent.

Produces the same result dictionary as the tabular :func:`taxi_rl.train.train_agent`
so DQN flows through the identical save / aggregate / evaluate / plot pipeline.
Requires ``torch`` (``uv sync --extra dqn``); otherwise it is skipped.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .agents.dqn import DQNAgent, DQNHyperparameters
from .env_utils import get_action_mask, make_env
from .evaluate import evaluate_policy
from .io_utils import save_run


def _greedy_rollout(env, q_table, episodes, rng, use_action_mask):
    rewards = np.empty(episodes); lengths = np.empty(episodes); succ = np.empty(episodes)
    for ep in range(episodes):
        obs, info = env.reset()
        mask = get_action_mask(info) if use_action_mask else None
        total_r, length, terminated = 0.0, 0, False
        while True:
            q = q_table[obs]
            if mask is not None:
                q = np.where(mask > 0, q, -np.inf)
            action = int(np.argmax(q))
            obs, reward, terminated, truncated, info = env.step(action)
            mask = get_action_mask(info) if use_action_mask else None
            total_r += reward; length += 1
            if terminated or truncated:
                break
        rewards[ep] = total_r; lengths[ep] = length; succ[ep] = 1.0 if terminated else 0.0
    return rewards.mean(), lengths.mean(), succ.mean()


def train_dqn(episodes: int, seed: int, use_action_mask: bool = False,
              hp: Optional[DQNHyperparameters] = None, eval_every: int = 200,
              eval_episodes: int = 30, snapshot_every: int = 500,
              max_episode_steps: int = 200, progress: bool = False) -> dict:
    env = make_env(render_mode=None, max_episode_steps=max_episode_steps)
    eval_env = make_env(render_mode=None, max_episode_steps=max_episode_steps)
    eval_env.reset(seed=seed + 777)
    eval_rng = np.random.default_rng(seed + 999)
    env.action_space.seed(seed)
    agent = DQNAgent(500, 6, hp=hp, seed=seed)

    ep_rewards = np.empty(episodes, dtype=np.float32)
    ep_lengths = np.empty(episodes, dtype=np.int32)
    ep_success = np.empty(episodes, dtype=np.int8)
    ep_illegal = np.empty(episodes, dtype=np.int16)
    ep_epsilon = np.empty(episodes, dtype=np.float32)
    snaps, snap_eps = [], []
    geval_at, geval_r, geval_l, geval_s = [], [], [], []

    iterator = range(episodes)
    if progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc=f"dqn seed={seed}")

    eval_overhead = 0.0
    start = time.perf_counter()
    total_steps = 0
    first = True
    for ep in iterator:
        ep_epsilon[ep] = agent.epsilon
        if first:
            obs, info = env.reset(seed=seed); first = False
        else:
            obs, info = env.reset()
        mask = get_action_mask(info) if use_action_mask else None
        total_r, length, illegal, terminated = 0.0, 0, 0, False
        while True:
            action = agent.select_action(obs, mask)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_mask = get_action_mask(info) if use_action_mask else None
            agent.remember(obs, action, reward, next_obs, terminated, next_mask)
            total_steps += 1
            if total_steps % agent.hp.train_freq == 0:
                agent.learn()
            total_r += reward; length += 1
            if reward == -10:
                illegal += 1
            obs, mask = next_obs, next_mask
            if terminated or truncated:
                break
        agent.decay_epsilon("episode")
        ep_rewards[ep] = total_r; ep_lengths[ep] = length
        ep_success[ep] = 1 if terminated else 0; ep_illegal[ep] = illegal

        if (ep + 1) % eval_every == 0 or (ep + 1) == episodes:
            t_eval = time.perf_counter()
            qt = agent.greedy_table()
            gr, gl, gs = _greedy_rollout(eval_env, qt, eval_episodes, eval_rng, use_action_mask)
            eval_overhead += time.perf_counter() - t_eval
            geval_at.append(ep + 1); geval_r.append(gr); geval_l.append(gl); geval_s.append(gs)
        if (ep + 1) % snapshot_every == 0 or (ep + 1) == episodes:
            snaps.append(agent.greedy_policy().astype(np.int8)); snap_eps.append(ep + 1)

    train_time = time.perf_counter() - start - eval_overhead
    env.close(); eval_env.close()
    return {
        "algorithm": "dqn", "seed": seed, "use_action_mask": use_action_mask,
        "episodes": episodes, "hp": (hp or DQNHyperparameters()).__dict__,
        "episode_rewards": ep_rewards, "episode_lengths": ep_lengths,
        "episode_successes": ep_success, "episode_illegals": ep_illegal,
        "episode_epsilon": ep_epsilon,
        "eval_curve_episodes": np.asarray(geval_at, dtype=np.int32),
        "eval_curve_reward": np.asarray(geval_r, dtype=np.float32),
        "eval_curve_length": np.asarray(geval_l, dtype=np.float32),
        "eval_curve_success": np.asarray(geval_s, dtype=np.float32),
        "policy_snapshots": np.asarray(snaps, dtype=np.int8),
        "snapshot_episodes": np.asarray(snap_eps, dtype=np.int32),
        "q_table": agent.greedy_table().astype(np.float32),
        "training_time_s": train_time, "total_env_steps": int(ep_lengths.sum()),
        "convergence_window": 100, "convergence_threshold": 7.0,
    }


def run_dqn_experiment(episodes: int = 3000, seeds=(0, 1, 2),
                       use_action_mask: bool = False) -> list[dict]:
    results = []
    for seed in seeds:
        t0 = time.perf_counter()
        res = train_dqn(episodes, seed, use_action_mask=use_action_mask)
        ev = evaluate_policy(res["q_table"], episodes=1000, seed=seed,
                             use_action_mask=use_action_mask)
        save_run("dqn", res, ev)
        from .metrics import evaluation_summary
        es = evaluation_summary(ev)
        print(f"  [dqn] seed={seed} evalR={es['eval_avg_reward']:7.2f} "
              f"succ={es['eval_success_rate']:.3f} time={time.perf_counter()-t0:.1f}s",
              flush=True)
        results.append(es)
    return results
