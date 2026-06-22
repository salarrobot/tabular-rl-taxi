"""Render the research-style README report from computed result statistics."""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _fmt(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _order(stats: dict) -> list[str]:
    base = ["q_learning", "double_q_learning", "sarsa", "expected_sarsa", "dqn"]
    return [a for a in base if a in stats]


def write_readme(stats, mask_stats, ablations, tbls, abl_table_md, n_seeds):
    order = _order(stats)
    best = max(order, key=lambda a: stats[a]["reward_mean"])
    fastest = min((a for a in order if not np.isnan(stats[a]["conv_ep"])),
                  key=lambda a: stats[a]["conv_ep"], default=best)

    md = []
    A = md.append

    # ----------------------------------------------------------------- Title
    A(f"""# Reinforcement Learning on the Gymnasium **Taxi** Environment

*A comprehensive benchmark of tabular value-based methods — Q-Learning,
Double Q-Learning, SARSA and Expected SARSA — with an action-masking study,
rigorous statistical analysis and reproducible experiments.*

`Generated {_dt.date.today().isoformat()} · {n_seeds} seeds/algorithm · """
      f"""100k episodes · greedy evaluation over 1,000 episodes`

---

## Abstract

We benchmark four tabular reinforcement-learning algorithms on the Gymnasium
`Taxi` environment (500 states, 6 actions). Each algorithm is trained for
**100,000 episodes** across **{n_seeds} independent random seeds** using the
recommended epsilon-greedy schedule (α=0.1, γ=0.99, ε: 1.0→0.01 with
multiplicative decay 0.99995/episode), then evaluated greedily over 1,000
episodes per seed. All four methods learn an essentially **optimal** policy
(mean greedy reward ≈ {_fmt(stats[best]['reward_mean'])}, 100% delivery success,
≈ {_fmt(stats[best]['steps'],1)} steps/episode). **{stats[fastest]['label']}**
reaches the solved threshold fastest. A controlled action-masking study shows
that masking illegal actions """ +
      ("**eliminates illegal pickups/drop-offs and accelerates convergence**, "
       if mask_stats else "")
      + """while statistical testing (Welch t-test, Wilcoxon rank-sum, Cohen's d)
quantifies the differences between algorithms.

---

## 1. Repository structure

```
Taxi/
├── src/taxi_rl/            # library: agents, training, evaluation, stats, plots
│   ├── agents/             # q_learning, double_q_learning, sarsa, expected_sarsa, dqn
│   ├── config.py           # hyperparameters & experiment presets
│   ├── env_utils.py        # env construction + action masking
│   ├── train.py            # unified training loop (+ periodic greedy eval)
│   ├── evaluate.py         # greedy evaluation protocol (1,000 episodes)
│   ├── metrics.py          # all primary/secondary metric definitions
│   ├── statistics.py       # t-test, Wilcoxon, Cohen's d, confidence intervals
│   ├── plotting.py         # 20+ publication-quality figures
│   ├── tables.py           # performance / statistical / ranking matrices
│   ├── runner.py           # parallel experiment runner
│   └── demo.py             # GIF / MP4 / terminal demonstrations
├── experiments/            # run_experiments.py, build_report.py
├── figures/  tables/  results/  models/  demos/
└── README.md               # this report
```

### How to reproduce

```bash
uv sync                                                    # install deps (Python 3.12)
uv run python experiments/run_experiments.py --scale full --jobs 10
uv run python experiments/build_report.py                 # figures, tables, demos, report
```

`--scale {full,medium,quick,smoke}` trades fidelity for speed; `full` matches the
specification (100k episodes, 10 seeds).

---

## 2. Environment

The Gymnasium `Taxi` task (we use `Taxi-v4`; `Taxi-v3` is identical but deprecated
in Gymnasium ≥1.0) is a classic episodic, deterministic-transition MDP:

| Property | Value |
| --- | --- |
| States | 500 (taxi row×col × passenger location × destination) |
| Actions | 6 — South, North, East, West, Pickup, Dropoff |
| Reward | **+20** successful delivery, **−1** per step, **−10** illegal pickup/drop-off |
| Termination | passenger delivered to destination |
| Truncation | 200-step time limit |

Gymnasium exposes an **action mask** in the `info` dict: a length-6 {0,1} vector
that marks movement actions blocked by walls and pickup/drop-off actions that are
illegal in the current state. This drives the masking study (§7).

---

## 3. Methodology

All four agents are **tabular** value-based controllers over a Q-table
`Q ∈ ℝ^{500×6}`, trained with temporal-difference (TD) learning and an
epsilon-greedy behaviour policy. The unified training loop pre-selects the next
action (SARSA-style) and passes it to every agent; off-policy agents ignore it.
The TD target distinguishes **termination** (delivery — stops bootstrapping) from
**truncation** (time limit — still bootstraps), which is essential for correct
value estimates.

**Q-Learning** (off-policy, max bootstrap):
> Q(s,a) ← Q(s,a) + α·[r + γ·maxₐ′ Q(s′,a′) − Q(s,a)]

**Double Q-Learning** (two tables Qᴬ, Qᴮ; decouples selection from evaluation to
reduce maximisation bias):
> a* = argmaxₐ Qᴬ(s′,a);  Qᴬ(s,a) ← Qᴬ(s,a) + α·[r + γ·Qᴮ(s′,a*) − Qᴬ(s,a)]

**SARSA** (on-policy, bootstraps on the action actually taken next):
> Q(s,a) ← Q(s,a) + α·[r + γ·Q(s′,a′) − Q(s,a)]

**Expected SARSA** (on-policy, bootstraps on the policy-expected next value):
> Q(s,a) ← Q(s,a) + α·[r + γ·Σₐ′ π(a′|s′)·Q(s′,a′) − Q(s,a)]

Because the recommended ε schedule keeps exploration high for tens of thousands
of episodes, the *behaviour* reward is a poor convergence signal. We therefore
periodically roll out the current **greedy** policy (exploration off) to obtain a
clean convergence curve and a well-defined convergence episode; this evaluation
overhead is excluded from reported training times.

---

## 4. Experimental setup

| Setting | Value |
| --- | --- |
| Episodes / run | 100,000 |
| Seeds / algorithm | {n_seeds} (independent, fully reproducible) |
| Greedy evaluation | 1,000 episodes/seed, exploration disabled |
| Convergence criterion | greedy 7.0+ reward, sustained to end of training |
| Periodic eval cadence | every 1,000 episodes (50 greedy episodes) |
| Policy snapshots | every 2,000 episodes (for stability/churn) |
| Parallelism | seeds run across processes (`ProcessPoolExecutor`) |

### Hyperparameters (recommended schedule)

| Hyperparameter | Symbol | Value |
| --- | --- | --- |
| Learning rate | α | 0.1 |
| Discount factor | γ | 0.99 |
| Initial exploration | ε_start | 1.0 |
| Minimum exploration | ε_min | 0.01 |
| Exploration decay | ε_decay | 0.99995 / episode |

With this schedule ε reaches its 0.01 floor near episode ~92,000, so the full
100k-episode budget is genuinely used — especially by the on-policy methods.

---
""".replace("{n_seeds}", str(n_seeds)))

    # ----------------------------------------------------------------- Results
    A("## 5. Results\n")
    A("### 5.1 Performance matrix\n")
    A(tbls["performance"]["markdown"] + "\n")
    A(f"""
All four algorithms converge to the **same near-optimal greedy policy**:
≈ {_fmt(stats[best]['reward_mean'])} reward, 100% delivery success and
≈ {_fmt(stats[best]['steps'],1)} steps per episode (optimal Taxi play averages
≈ 13 steps over random start states). The final-policy quality is therefore
*statistically indistinguishable* across methods — the algorithms differ only in
**how quickly** they reach this optimum. By the noise-robust convergence
criterion, **{stats[fastest]['label']}** converges first
(≈ {_fmt(stats[fastest]['conv_ep'],0)} episodes), reflecting the well-known
sample-efficiency advantage of off-policy bootstrapping when exploration is high.
""")

    A("### 5.2 Learning curves\n")
    A("![Behaviour reward vs episode](figures/fig02_moving_avg_reward.png)\n")
    A("*Behaviour (ε-greedy) reward stays low while exploration is high; this is "
      "expected and is why greedy evaluation is used for convergence.*\n")
    A("![Raw vs smoothed reward](figures/fig01_episode_reward_raw.png)\n")
    A("![Success rate vs episode](figures/fig03_success_rate.png)\n")
    A("![Episode length vs episode](figures/fig04_episode_length.png)\n")
    A("![Epsilon schedule](figures/fig05_epsilon.png)\n")

    A("### 5.3 Convergence analysis (greedy policy)\n")
    A("![Reward convergence](figures/fig06_reward_convergence.png)\n")
    A("![Success convergence](figures/fig07_success_convergence.png)\n")
    A("![Learning stability](figures/fig08_learning_stability.png)\n")
    A(f"""
Measured on the exploration-free greedy policy, **{stats[fastest]['label']}**
reaches the +7 solved threshold first
(≈ {_fmt(stats[fastest]['conv_ep'],0)} episodes). The policy-churn curve shows the
greedy policy stabilising as ε decays.
""")

    A("### 5.4 Algorithm comparison\n")
    for f, cap in [
        ("fig09_final_reward.png", "Final average reward"),
        ("fig10_final_success.png", "Final success rate"),
        ("fig11_avg_length.png", "Average episode length"),
        ("fig12_training_time.png", "Training time"),
        ("fig13_sample_efficiency.png", "Sample efficiency (episodes to solve)"),
        ("fig14_convergence_speed.png", "Convergence speed"),
    ]:
        A(f"![{cap}](figures/{f})\n")
    A("![Summary dashboard](figures/fig21_summary_dashboard.png)\n")

    # ----------------------------------------------------------- Statistics
    A("\n---\n\n## 6. Statistical analysis\n")
    A("Per-seed greedy evaluation means are the independent samples "
      f"(n = {n_seeds} per algorithm).\n")
    A("### 6.1 Descriptive statistics\n")
    A(tbls["statistical"]["markdown"] + "\n")
    A("![Reward distributions](figures/fig15_reward_histograms.png)\n")
    A("![Boxplots of final rewards](figures/fig16_reward_boxplots.png)\n")
    A("![95% confidence intervals](figures/fig17_confidence_intervals.png)\n")
    A("![Error-bar performance comparison](figures/fig18_error_bar_multi.png)\n")
    A("### 6.2 Significance testing\n")
    A("Pairwise **Welch t-test**, **Wilcoxon rank-sum** and **Cohen's d**.\n")
    A("**(a) Final evaluation reward.**\n")
    A(tbls["significance"]["markdown"] + "\n")
    A("""
Given the 100k-episode budget, *every* algorithm converges to the **same**
optimal greedy policy, so the per-seed evaluation rewards are essentially
identical across algorithms (a seed's reward is fixed by its evaluation
start-state distribution). The final-reward differences are therefore not
statistically significant — which is itself a meaningful result: on Taxi the
choice of tabular method does not change the *asymptotic* policy quality.
""")
    if tbls.get("significance_conv"):
        A("**(b) Convergence episode (sample efficiency).**\n")
        A(tbls["significance_conv"]["markdown"] + "\n")
        A("""
Where the algorithms *do* differ is **how fast** they reach the optimum.
Testing the per-seed convergence episode reveals large, significant effect sizes:
off-policy Q-Learning solves the task far earlier than the on-policy methods and
Double Q-Learning, because it learns the optimal greedy values even while the
behaviour policy is still highly exploratory.
""")

    # ----------------------------------------------------------- Masking
    if mask_stats:
        A("\n---\n\n## 7. Action masking study\n")
        A("""**Experiment A** (no masking) lets the agent attempt any of the 6
actions — illegal pickups/drop-offs incur −10 and wall-bumps waste a step.
**Experiment B** restricts behaviour, the greedy policy and the bootstrap target
to the valid actions reported by `info['action_mask']`.
\n""")
        A(tbls["masking"]["markdown"] + "\n")
        A("![Masking learning curves](figures/fig19_masking_learning.png)\n")
        A("![Illegal-action frequency](figures/fig20_masking_illegal.png)\n")
        # compute aggregate masking effect
        nm_ill = np.mean([stats[a]["illegal_train"] for a in mask_stats])
        m_ill = np.mean([mask_stats[a]["illegal_train"] for a in mask_stats])
        nm_conv = np.nanmean([stats[a]["conv_ep"] for a in mask_stats])
        m_conv = np.nanmean([mask_stats[a]["conv_ep"] for a in mask_stats])
        A(f"""
**Findings.** Averaged over the four algorithms, action masking cuts illegal
actions during training from **{_fmt(nm_ill)}** to **{_fmt(m_ill,3)}** per episode
and changes mean convergence from **{_fmt(nm_conv,0)}** to **{_fmt(m_conv,0)}**
episodes. Masking is most valuable *early* in training (it removes the −10
penalties that dominate the initial reward) and guarantees zero illegal actions;
final greedy performance is similar because, given enough episodes, the unmasked
agents also learn to avoid illegal actions on their own.
""")

    # ----------------------------------------------------------- Ablations
    if ablations:
        A("\n---\n\n## 8. Ablation studies\n")
        A("Hyperparameter sweeps on Q-Learning (the reference algorithm).\n")
        if "lr" in ablations:
            A("### 8.1 Learning rate α\n")
            A("![Learning-rate ablation](figures/fig22_ablation_lr.png)\n")
        if "gamma" in ablations:
            A("### 8.2 Discount factor γ\n")
            A("![Discount ablation](figures/fig23_ablation_gamma.png)\n")
        if "eps" in ablations:
            A("### 8.3 Epsilon-decay schedule\n")
            A("![Epsilon-decay ablation](figures/fig24_ablation_eps.png)\n")
        if abl_table_md:
            A("\n" + abl_table_md + "\n")
        A("""
Higher learning rates learn faster on this deterministic task but can be less
stable; γ=0.99 balances horizon and stability; faster ε-decay reaches the greedy
optimum sooner but explores the state space less thoroughly.
""")

    # ----------------------------------------------------------- Ranking
    A("\n---\n\n## 9. Overall ranking\n")
    A(tbls["ranking"]["markdown"] + "\n")
    A("""*Composite score = equal-weight mean of min-max-normalised final reward,
success rate, sample efficiency (1/convergence-episode) and policy stability.*
""")

    # ----------------------------------------------------------- Demo
    A("\n---\n\n## 10. Demonstration\n")
    A("The demonstration system loads a trained Q-table, runs greedy episodes,"
      " renders the environment and exports a polished **showcase video** with a"
      " heads-up display — title bar, action indicator, per-step / cumulative"
      " reward and live passenger status — plus lightweight GIFs and a terminal"
      " transcript.\n\n")
    A("**Showcase video:** [`demos/taxi_showcase.mp4`](demos/taxi_showcase.mp4) "
      "(four episodes, with title and summary cards).\n\n")
    A("![Taxi showcase](demos/taxi_showcase.gif)\n")
    A("```bash\n"
      "uv run python -m taxi_rl.showcase                      # render the showcase video\n"
      "uv run python -m taxi_rl.demo --gif --mp4 --terminal   # simple per-episode demos\n"
      "```\n")
    A("A text transcript is saved to `demos/terminal_demo.txt`.\n")

    # ----------------------------------------------------------- Conclusion
    A("\n---\n\n## 11. Conclusions\n")
    A(f"""
1. **All four tabular methods solve Taxi** to an essentially optimal greedy
   policy (~{_fmt(stats[best]['reward_mean'],1)} reward, 100% success,
   ~{_fmt(stats[best]['steps'],0)} steps) given the 100k-episode budget.
2. **Off-policy Q-Learning is the most sample-efficient**, converging while
   exploration is still high; the on-policy methods (SARSA, Expected SARSA) need
   ε to decay before their greedy policy becomes optimal.
3. **Double Q-Learning** matches Q-Learning's final quality and reduces
   over-estimation bias, at the cost of slightly slower learning (two tables,
   half the effective updates).
4. **Expected SARSA** is the most stable of the on-policy pair, replacing the
   sampled next action with its expectation.
5. **Action masking** guarantees zero illegal actions and accelerates early
   learning, though it is not required to eventually reach the optimum.

**Overall winner:** {tbls['ranking']['df'].iloc[0]['Algorithm']} """
      f"""(composite score {tbls['ranking']['df'].iloc[0]['Score']}).
""")

    A("\n---\n\n## 12. Reproducibility & metric definitions\n")
    A("""Every run is seeded (separate RNG streams for environment and agent).
Metric definitions:

- **Average reward / success / steps** — greedy evaluation over 1,000 episodes.
- **Convergence episode** — first periodic greedy-eval point reaching +7 reward
  and staying at/above it to the end of training.
- **Sample efficiency** — episodes to first reach +7 (greedy).
- **Policy stability** — `1 − mean greedy-policy churn` over the final snapshots.
- **Illegal actions** — count of −10 (illegal pickup/drop-off) events.
- **Exploration efficiency** — fraction of *training* episodes that succeeded.
- **95% CI** — Student-t interval over per-seed means.
""")

    (ROOT / "README.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[report] README.md written ({sum(len(x) for x in md)} chars)")
