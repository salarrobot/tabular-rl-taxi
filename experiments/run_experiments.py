"""Run the Taxi-RL training experiments (main comparison, action masking, ablations).

Examples
--------
    # Full specification: 4 algorithms x 10 seeds x 100k episodes (+ masking + ablations)
    uv run python experiments/run_experiments.py --scale full --jobs 10

    # Fast development run
    uv run python experiments/run_experiments.py --scale quick --jobs 8 --phases main

Phases: ``main`` (no masking), ``mask`` (action masking), ``ablation`` (LR / gamma
/ epsilon-decay sweeps on Q-Learning), ``dqn`` (optional deep RL extension).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

# Force UTF-8 stdout so unicode in logs/tables never crashes the Windows console.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from taxi_rl.config import (
    ABLATION_EPS_DECAYS,
    ABLATION_GAMMAS,
    ABLATION_LEARNING_RATES,
    SCALE_PRESETS,
    TABULAR_ALGORITHMS,
    recommended_hp,
)
from taxi_rl.runner import Job, run_jobs


def tag(value) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def main_jobs(episodes, seeds, use_mask, experiment):
    jobs = []
    for algo in TABULAR_ALGORITHMS:
        for seed in seeds:
            jobs.append(Job(
                experiment=experiment, algorithm=algo, hp=recommended_hp(),
                episodes=episodes, seed=seed, use_action_mask=use_mask,
                save_model=(seed == seeds[0]),
            ))
    return jobs


def ablation_jobs(episodes, seeds):
    """LR, gamma and epsilon-decay sweeps on Q-Learning (the reference algorithm)."""
    jobs = []
    # Learning rate
    for alpha in ABLATION_LEARNING_RATES:
        hp = recommended_hp(); hp.alpha = alpha
        for seed in seeds:
            jobs.append(Job(experiment=f"abl_lr__{tag(alpha)}", algorithm="q_learning",
                            hp=hp, episodes=episodes, seed=seed))
    # Discount factor
    for gamma in ABLATION_GAMMAS:
        hp = recommended_hp(); hp.gamma = gamma
        for seed in seeds:
            jobs.append(Job(experiment=f"abl_gamma__{tag(gamma)}", algorithm="q_learning",
                            hp=hp, episodes=episodes, seed=seed))
    # Epsilon decay schedule
    for decay in ABLATION_EPS_DECAYS:
        hp = recommended_hp(); hp.epsilon_decay = decay
        for seed in seeds:
            jobs.append(Job(experiment=f"abl_eps__{tag(decay)}", algorithm="q_learning",
                            hp=hp, episodes=episodes, seed=seed))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", default="full", choices=list(SCALE_PRESETS))
    ap.add_argument("--jobs", type=int, default=10, help="parallel worker processes")
    ap.add_argument("--phases", default="main,mask,ablation",
                    help="comma list of: main,mask,ablation,dqn")
    ap.add_argument("--episodes", type=int, default=None, help="override episode count")
    ap.add_argument("--seeds", type=int, default=None, help="override number of seeds")
    ap.add_argument("--abl-episodes", type=int, default=30_000,
                    help="episodes per ablation run")
    ap.add_argument("--abl-seeds", type=int, default=5, help="seeds per ablation run")
    args = ap.parse_args()

    preset = SCALE_PRESETS[args.scale]
    episodes = args.episodes or preset["episodes"]
    seeds = tuple(range(args.seeds)) if args.seeds else preset["seeds"]
    abl_episodes = args.abl_episodes if args.scale in ("full", "medium") else episodes
    abl_seeds = tuple(range(args.abl_seeds)) if args.scale in ("full", "medium") \
        else tuple(range(min(3, len(seeds))))
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]

    print("=" * 70)
    print(f"Taxi-RL experiments | scale={args.scale} episodes={episodes} "
          f"seeds={len(seeds)} jobs={args.jobs}")
    print(f"phases={phases}  ablation: episodes={abl_episodes} seeds={len(abl_seeds)}")
    print("=" * 70, flush=True)

    summary = {}
    t0 = time.perf_counter()

    if "main" in phases:
        jobs = main_jobs(episodes, seeds, use_mask=False, experiment="main")
        summary["main"] = run_jobs(jobs, args.jobs, "MAIN (no masking)")

    if "mask" in phases:
        jobs = main_jobs(episodes, seeds, use_mask=True, experiment="mask")
        summary["mask"] = run_jobs(jobs, args.jobs, "ACTION MASKING")

    if "ablation" in phases:
        jobs = ablation_jobs(abl_episodes, abl_seeds)
        summary["ablation"] = run_jobs(jobs, args.jobs, "ABLATIONS")

    if "dqn" in phases:
        from taxi_rl.dqn_runner import run_dqn_experiment
        summary["dqn"] = run_dqn_experiment(
            episodes=min(episodes, 3000), seeds=tuple(range(min(5, len(seeds)))))

    elapsed = time.perf_counter() - t0
    print("=" * 70)
    print(f"All requested phases complete in {elapsed/60:.1f} min")
    print("=" * 70)
    from taxi_rl.io_utils import RESULTS_DIR
    (RESULTS_DIR / "run_summary.json").write_text(
        json.dumps({"scale": args.scale, "episodes": episodes,
                    "n_seeds": len(seeds), "phases": phases,
                    "elapsed_min": elapsed / 60}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
