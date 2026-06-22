"""Quick convergence sanity check at medium scale for the slower-converging agents."""
import time
from taxi_rl.config import recommended_hp
from taxi_rl.train import train_agent
from taxi_rl.evaluate import evaluate_policy
from taxi_rl.metrics import evaluation_summary, training_summary

hp = recommended_hp()
for algo in ["double_q_learning", "sarsa", "expected_sarsa"]:
    t0 = time.perf_counter()
    res = train_agent(algo, hp, episodes=60_000, seed=0, use_action_mask=False)
    dt = time.perf_counter() - t0
    ev = evaluate_policy(res["q_table"], episodes=500, seed=0, use_action_mask=False)
    es = evaluation_summary(ev)
    ts = training_summary(res)
    print(f"{algo:18s} train60k={dt:6.1f}s steps={res['total_env_steps']:>9d} "
          f"evalR={es['eval_avg_reward']:7.2f} succ={es['eval_success_rate']:.3f} "
          f"len={es['eval_avg_length']:5.1f} conv_ep={ts['convergence_episode']}",
          flush=True)
