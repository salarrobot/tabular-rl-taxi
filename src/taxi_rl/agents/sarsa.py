"""SARSA: on-policy TD control bootstrapping on the action actually taken next."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import TabularAgent


class SarsaAgent(TabularAgent):
    """SARSA.

    Update:  Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s', a') - Q(s,a)]

    where ``a'`` is the action the (epsilon-greedy) behaviour policy will take in
    ``s'``.  The training loop selects ``a'`` and passes it in as ``next_action``.
    """

    on_policy = True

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
        if done or next_action is None:
            target = reward
        else:
            target = reward + self.gamma * self.Q[next_state, next_action]
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
