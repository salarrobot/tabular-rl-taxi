"""Lightweight correctness tests for the agents and core utilities.

Run with:  uv run python -m pytest tests/test_agents.py   (or just execute it)
"""

from __future__ import annotations

import numpy as np

from taxi_rl.agents import make_agent
from taxi_rl.config import recommended_hp
from taxi_rl.metrics import convergence_from_curve, moving_average
from taxi_rl.statistics import cohens_d, describe


def _agent(name):
    return make_agent(name, recommended_hp(), 5, 3, rng=np.random.default_rng(0))


def test_masked_argmax_respects_mask():
    a = _agent("q_learning")
    a.Q[0] = np.array([10.0, 5.0, 1.0])
    mask = np.array([0, 1, 1], dtype=np.int8)
    # Greedy under mask must avoid the (masked) best action 0.
    actions = {a.select_action(0, mask, greedy=True) for _ in range(20)}
    assert actions <= {1, 2}


def test_expected_sarsa_policy_probs_sum_to_one():
    a = _agent("expected_sarsa")
    a.epsilon = 0.3
    p = a.policy_probabilities(0, mask=np.array([1, 1, 0], dtype=np.int8))
    assert abs(p.sum() - 1.0) < 1e-9
    assert p[2] == 0.0  # masked action has zero probability


def test_q_learning_update_moves_toward_target():
    a = _agent("q_learning")
    before = a.Q[0, 0]
    a.update(0, 0, reward=1.0, next_state=1, done=True)
    assert a.Q[0, 0] > before  # positive reward, terminal -> value increases


def test_double_q_uses_two_tables():
    a = _agent("double_q_learning")
    for _ in range(50):
        a.update(0, 1, reward=2.0, next_state=2, done=False)
    # At least one of the two tables must have been updated at index (0,1).
    assert (a.QA[0, 1] != 0) or (a.QB[0, 1] != 0)


def test_all_agents_learn_simple_chain():
    """On a deterministic 3-state chain, the value of the rewarding action grows."""
    for name in ["q_learning", "double_q_learning", "sarsa", "expected_sarsa"]:
        a = make_agent(name, recommended_hp(), 3, 2, rng=np.random.default_rng(1))
        for _ in range(200):
            a.update(0, 1, reward=1.0, next_state=1, done=True, next_action=0)
        q = a.greedy_table()
        assert q[0, 1] > q[0, 0]


def test_moving_average_matches_reference():
    x = np.arange(1, 6, dtype=float)  # 1..5
    ma = moving_average(x, 2)
    assert np.allclose(ma, [1.0, 1.5, 2.5, 3.5, 4.5])


def test_convergence_detection():
    eps = np.array([1000, 2000, 3000, 4000])
    vals = np.array([2.0, 7.5, 7.8, 8.0])  # sustained from ep 2000
    assert convergence_from_curve(eps, vals, 7.0) == 2000
    vals2 = np.array([7.5, 2.0, 7.8, 8.0])  # not sustained from start
    assert convergence_from_curve(eps, vals2, 7.0) == 3000


def test_statistics_describe_and_cohens_d():
    s = describe([1, 2, 3, 4, 5])
    assert s["mean"] == 3.0 and s["min"] == 1.0 and s["max"] == 5.0
    assert s["ci_low"] < 3.0 < s["ci_high"]
    d = cohens_d([10, 11, 12], [1, 2, 3])
    assert d > 2.0  # large positive effect


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except Exception:
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{passed}/{len(fns)} tests passed")
