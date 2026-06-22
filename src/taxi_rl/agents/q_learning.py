"""Q-Learning: off-policy TD control with a max-bootstrap target."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import TabularAgent


class QLearningAgent(TabularAgent):
    """Watkins' Q-Learning.

    Update:  Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]

    When an action mask is supplied the bootstrap maximum is taken over the valid
    actions of the successor state, matching the masked behaviour policy.
    """

    on_policy = False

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
            q_next = self.Q[next_state]
            if next_mask is not None:
                valid = np.flatnonzero(next_mask)
                best = q_next[valid].max()
            else:
                best = q_next.max()
            target = reward + self.gamma * best
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
