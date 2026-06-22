"""Expected SARSA: on-policy TD control that bootstraps on the *expected* value
of the next state under the current policy, eliminating the variance from
sampling the next action."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import TabularAgent


class ExpectedSarsaAgent(TabularAgent):
    """Expected SARSA.

    Update:  Q(s,a) <- Q(s,a) + alpha * [r + gamma * sum_a' pi(a'|s') Q(s',a') - Q(s,a)]

    The expectation is taken under the epsilon-greedy policy (restricted to valid
    actions when masking is enabled), using the agent's current epsilon.
    """

    on_policy = True  # uses the behaviour policy's expectation, but no sampled a'

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.Q = self._new_table()

    def q_values(self, state: int) -> np.ndarray:
        return self.Q[state]

    def greedy_table(self) -> np.ndarray:
        return self.Q

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
        next_mask: Optional[np.ndarray] = None,
        next_action: Optional[int] = None,
    ) -> None:
        if done:
            target = reward
        else:
            probs = self.policy_probabilities(next_state, next_mask)
            expected_q = float(np.dot(probs, self.Q[next_state]))
            target = reward + self.gamma * expected_q
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
