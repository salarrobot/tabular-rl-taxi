"""Double Q-Learning: decouples action selection from evaluation to reduce the
maximisation (over-estimation) bias of Q-Learning (van Hasselt, 2010)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import TabularAgent


class DoubleQLearningAgent(TabularAgent):
    """Double Q-Learning with two value tables ``QA`` and ``QB``.

    On each step, with probability 1/2 we update one table using the *other* for
    the bootstrap value:

        a* = argmax_a QA(s', a)
        QA(s,a) <- QA(s,a) + alpha * [r + gamma * QB(s', a*) - QA(s,a)]

    (and symmetrically for QB).  Behaviour and the final greedy policy use the sum
    ``QA + QB``.
    """

    on_policy = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.QA = self._new_table()
        self.QB = self._new_table()

    def q_values(self, state: int) -> np.ndarray:
        return self.QA[state] + self.QB[state]

    def greedy_table(self) -> np.ndarray:
        return self.QA + self.QB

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
        valid = np.flatnonzero(next_mask) if next_mask is not None else None

        if self.rng.random() < 0.5:
            primary, other = self.QA, self.QB
        else:
            primary, other = self.QB, self.QA

        if done:
            target = reward
        else:
            q_primary_next = primary[next_state]
            if valid is not None:
                a_star = valid[int(np.argmax(q_primary_next[valid]))]
            else:
                a_star = int(np.argmax(q_primary_next))
            target = reward + self.gamma * other[next_state, a_star]
        primary[state, action] += self.alpha * (target - primary[state, action])
