"""Aggregate results, render every figure and table, export demos and write the
research-style README report.

Run after ``run_experiments.py``:
    uv run python experiments/build_report.py
"""

from __future__ import annotations

import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from taxi_rl import plotting, tables
from taxi_rl.config import (
    ABLATION_EPS_DECAYS,
    ABLATION_GAMMAS,
    ABLATION_LEARNING_RATES,
    ALGO_LABELS,
    TABULAR_ALGORITHMS,
    recommended_hp,
)
from taxi_rl.io_utils import (
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    RUNS_DIR,
    TABLES_DIR,
    aggregate_all,
    aggregate_experiment,
)

from report_text import write_readme  # local module


def tag(value) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def have_runs(experiment: str) -> bool:
    return any(RUNS_DIR.glob(f"{experiment}__*.npz"))


def algo_stats(agg: dict, algo: str) -> dict:
    a = agg[algo]
    tm = a["train_metrics"]
    conv = tm["convergence_episode"]; conv = conv[conv > 0]
    ep_thr = tm["episodes_to_threshold"]; ep_thr = ep_thr[ep_thr > 0]
    return {
        "label": a["label"],
        "reward_mean": float(a["eval_reward_per_seed"].mean()),
        "reward_std": float(a["eval_reward_per_seed"].std()),
        "success": float(a["eval_success_per_seed"].mean()),
        "steps": float(a["eval_length_per_seed"].mean()),
        "illegal_train": float(tm["train_illegal_mean"].mean()),
        "illegal_eval": float(a["eval_illegal_per_seed"].mean()),
        "train_time": float(tm["training_time_s"].mean()),
        "conv_ep": float(conv.mean()) if conv.size else float("nan"),
        "ep_to_thr": float(ep_thr.mean()) if ep_thr.size else float("nan"),
        "stability": float(tm["policy_stability"].mean()),
        "n_seeds": a["n_seeds"],
        "eval_runtime": float(a["eval_runtime_per_seed"].mean()),
    }


def build_ablation(prefix: str, values, param_label: str, fig_name: str) -> dict:
    """Aggregate one hyperparameter sweep and plot its convergence curves."""
    agg_by_val = {}
    for v in values:
        exp = f"{prefix}__{tag(v)}"
        agg = aggregate_experiment(exp, "q_learning", False)
        if agg is not None:
            agg_by_val[str(v)] = agg
    if agg_by_val:
        plotting.fig_ablation_curves(agg_by_val, param_label, fig_name)
    # summary rows
    rows = []
    for v, agg in agg_by_val.items():
        s = algo_stats({"q_learning": agg}, "q_learning")
        rows.append({"value": v, **s})
    return {"agg": agg_by_val, "rows": rows, "param": param_label}


def main():
    t0 = time.perf_counter()
    print("[report] aggregating main comparison ...", flush=True)
    main_agg = aggregate_all("main", TABULAR_ALGORITHMS, use_mask=False)
    if not main_agg:
        raise SystemExit("No 'main' runs found. Run experiments first.")

    mask_agg = aggregate_all("mask", TABULAR_ALGORITHMS, use_mask=True) \
        if have_runs("mask") else None
    dqn_agg = aggregate_experiment("dqn", "dqn", False) if have_runs("dqn") else None
    if dqn_agg is not None:
        main_agg["dqn"] = dqn_agg

    print("[report] generating core figures ...", flush=True)
    plotting.generate_all(main_agg, mask_agg)

    print("[report] generating ablation figures ...", flush=True)
    ablations = {}
    if have_runs("abl_lr__" + tag(ABLATION_LEARNING_RATES[0])):
        ablations["lr"] = build_ablation("abl_lr", ABLATION_LEARNING_RATES,
                                         "learning rate α", "fig22_ablation_lr.png")
    if have_runs("abl_gamma__" + tag(ABLATION_GAMMAS[0])):
        ablations["gamma"] = build_ablation("abl_gamma", ABLATION_GAMMAS,
                                            "discount γ", "fig23_ablation_gamma.png")
    if have_runs("abl_eps__" + tag(ABLATION_EPS_DECAYS[0])):
        ablations["eps"] = build_ablation("abl_eps", ABLATION_EPS_DECAYS,
                                          "ε-decay", "fig24_ablation_eps.png")

    print("[report] generating tables ...", flush=True)
    tbls = tables.generate_all_tables(main_agg, mask_agg)
    # ablation table
    abl_table_md = build_ablation_table(ablations)
    if abl_table_md:
        (TABLES_DIR / "table6_ablation.md").write_text(abl_table_md, encoding="utf-8")

    print("[report] exporting demonstrations ...", flush=True)
    export_demos()

    print("[report] writing README ...", flush=True)
    stats = {algo: algo_stats(main_agg, algo) for algo in main_agg}
    mask_stats = {algo: algo_stats(mask_agg, algo) for algo in mask_agg} if mask_agg else None
    write_readme(stats, mask_stats, ablations, tbls, abl_table_md,
                 n_seeds=main_agg[list(main_agg)[0]]["n_seeds"])

    print(f"[report] done in {time.perf_counter()-t0:.1f}s", flush=True)


def build_ablation_table(ablations: dict) -> str:
    if not ablations:
        return ""
    lines = ["| Sweep | Value | Avg Reward | Success | Conv. Episode | Steps |",
             "| --- | --- | --- | --- | --- | --- |"]
    pretty = {"lr": "Learning rate α", "gamma": "Discount γ", "eps": "ε-decay"}
    for key, ab in ablations.items():
        for r in ab["rows"]:
            conv = f"{r['conv_ep']:.0f}" if not np.isnan(r["conv_ep"]) else "—"
            lines.append(f"| {pretty.get(key, key)} | {r['value']} | "
                         f"{r['reward_mean']:.2f} ± {r['reward_std']:.2f} | "
                         f"{r['success']*100:.1f}% | {conv} | {r['steps']:.1f} |")
    return "\n".join(lines)


def export_demos():
    from taxi_rl import demo
    from taxi_rl.showcase import make_showcase
    # Prefer the saved Q-Learning model; fall back to any main run.
    model = MODELS_DIR / "main__q_learning__mask0__seed0.npy"
    if model.exists():
        qt = np.load(model)
    else:
        runs = sorted(RUNS_DIR.glob("main__q_learning__mask0__seed*.npz"))
        if not runs:
            print("[demo] no model available; skipping demos")
            return
        qt = np.load(runs[0])["q_table"]
    # Polished multi-episode showcase video (MP4 + GIF).
    res = make_showcase(qt, seeds=(0, 1, 2, 3), algo_label="Q-Learning Agent",
                        out_stem="taxi_showcase")
    print(f"[demo] showcase: {res}")
    # Simple single-episode GIFs as lightweight alternatives.
    for seed in (0, 1, 2):
        demo.export_gif(qt, seed=seed, fps=3)
    demo.export_mp4(qt, seed=0, fps=3)
    # terminal transcript saved to file
    from taxi_rl.env_utils import make_env
    from taxi_rl.demo import rollout
    lines = []
    for seed in (0, 1):
        frames, transcript, st = rollout(qt, seed=seed, render_mode="ansi")
        lines.append(f"==== Episode seed={seed} ====")
        for (render, action, reward, total, step) in frames:
            lines.append(render)
            lines.append(f"  step={step:3d} action={action:8s} reward={reward:+.0f} cumulative={total:+.0f}")
        verdict = "DELIVERED" if st["success"] else "TIMED OUT"
        lines.append(f"--> {verdict} total={st['reward']:+.0f} steps={st['steps']}\n")
    from taxi_rl.io_utils import DEMOS_DIR
    (DEMOS_DIR / "terminal_demo.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
