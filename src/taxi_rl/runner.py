"""Parallel experiment runner.

Training jobs are run across processes with a :class:`ProcessPoolExecutor`.  The
worker entry point lives at module level so it is importable by child processes
on Windows (which uses the ``spawn`` start method).
"""

from __future__ import annotations

import dataclasses
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional

from .config import Hyperparameters
from .evaluate import evaluate_policy
from .io_utils import MODELS_DIR, save_run
from .metrics import evaluation_summary
from .train import train_agent


@dataclass
class Job:
    """A single training+evaluation run specification (one algorithm, one seed)."""

    experiment: str
    algorithm: str
    hp: Hyperparameters
    episodes: int
    seed: int
    use_action_mask: bool = False
    eval_episodes: int = 1_000
    eval_every: int = 1_000
    eval_episodes_train: int = 50
    snapshot_every: int = 2_000
    convergence_window: int = 100
    convergence_threshold: float = 7.0
    env_id: Optional[str] = None
    max_episode_steps: int = 200
    save_model: bool = False


def run_single_job(job: Job) -> dict:
    """Train, evaluate (1000 greedy episodes) and persist one run."""
    t0 = time.perf_counter()
    res = train_agent(
        algorithm=job.algorithm,
        hp=job.hp,
        episodes=job.episodes,
        seed=job.seed,
        use_action_mask=job.use_action_mask,
        env_id=job.env_id,
        max_episode_steps=job.max_episode_steps,
        snapshot_every=job.snapshot_every,
        eval_every=job.eval_every,
        eval_episodes=job.eval_episodes_train,
        convergence_window=job.convergence_window,
        convergence_threshold=job.convergence_threshold,
        progress=False,
    )
    ev = evaluate_policy(
        res["q_table"],
        episodes=job.eval_episodes,
        seed=job.seed,
        use_action_mask=job.use_action_mask,
        env_id=job.env_id,
        max_episode_steps=job.max_episode_steps,
    )
    save_run(job.experiment, res, ev)
    if job.save_model:
        import numpy as np
        np.save(MODELS_DIR / f"{job.experiment}__{job.algorithm}__mask{int(job.use_action_mask)}__seed{job.seed}.npy",
                res["q_table"])
    es = evaluation_summary(ev)
    return {
        "experiment": job.experiment,
        "algorithm": job.algorithm,
        "seed": job.seed,
        "use_action_mask": job.use_action_mask,
        "eval_reward": es["eval_avg_reward"],
        "eval_success": es["eval_success_rate"],
        "train_time_s": res["training_time_s"],
        "wall_time_s": time.perf_counter() - t0,
        "convergence_episodes": res["eval_curve_episodes"].tolist(),
    }


def run_jobs(jobs: list[Job], n_workers: int = 8, label: str = "") -> list[dict]:
    """Run a list of jobs in parallel, printing progress as each completes."""
    results = []
    total = len(jobs)
    print(f"[runner] {label}: {total} jobs on {n_workers} workers", flush=True)
    t0 = time.perf_counter()
    if n_workers <= 1:
        for i, job in enumerate(jobs, 1):
            r = run_single_job(job)
            results.append(r)
            _log(i, total, r, t0)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(run_single_job, j): j for j in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                _log(i, total, r, t0)
    print(f"[runner] {label}: done in {time.perf_counter()-t0:.1f}s", flush=True)
    return results


def _log(i, total, r, t0):
    print(f"  [{i:>3}/{total}] {r['algorithm']:18s} seed={r['seed']:>2} "
          f"mask={int(r['use_action_mask'])} | evalR={r['eval_reward']:7.2f} "
          f"succ={r['eval_success']:.3f} train={r['train_time_s']:6.1f}s "
          f"| elapsed={time.perf_counter()-t0:6.1f}s", flush=True)
