"""Base class for tabular value-based agents.

The base class implements the parts shared by Q-Learning, Double Q-Learning,
SARSA and Expected SARSA: epsilon-greedy action selection with optional action
masking, masked tie-breaking, and epsilon scheduling.  Subclasses implement the
value representation (one or two Q-tables) and the temporal-difference update.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class TabularAgent(ABC):
    """Abstract tabular agent over a discrete state/action MDP."""

    #: Whether the algorithm is on-policy (SARSA) and therefore needs the next
    #: action chosen by the behaviour policy to be passed to ``update``.
    on_policy: bool = False

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.99995,
        decay_per: str = "episode",
        optimistic_init: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.decay_per = decay_per
        self.optimistic_init = optimistic_init
        self.rng = rng if rng is not None else np.random.default_rng()

    # --------------------------------------------------------------------- #
    # Value access (implemented by subclasses)
    # --------------------------------------------------------------------- #
    @abstractmethod
    def q_values(self, state: int) -> np.ndarray:
        """Return the action-value estimates used for *behaviour* at ``state``.

        For single-table agents this is simply the row ``Q[state]``; for Double
        Q-Learning it is the sum/average of the two tables.
        """

    @abstractmethod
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
        """Apply one temporal-difference update."""

    @abstractmethod
    def greedy_table(self) -> np.ndarray:
        """Return the combined Q-table (n_states, n_actions) for greedy policy/IO."""

    # --------------------------------------------------------------------- #
    # Policy
    # --------------------------------------------------------------------- #
    def _masked_argmax(self, q: np.ndarray, mask: Optional[np.ndarray]) -> int:
        """Argmax over valid actions with uniform random tie-breaking."""
        if mask is not None:
            valid = np.flatnonzero(mask)
            qv = q[valid]
            best = valid[np.flatnonzero(qv == qv.max())]
        else:
            best = np.flatnonzero(q == q.max())
        if best.size == 1:
            return int(best[0])
        return int(self.rng.choice(best))

    def select_action(
        self,
        state: int,
        mask: Optional[np.ndarray] = None,
        greedy: bool = False,
    ) -> int:
        """Epsilon-greedy action selection.

        When ``mask`` is provided the random and greedy choices are restricted to
        the valid actions (action masking).  When ``greedy`` is ``True`` no
        exploration is performed (used during evaluation).
        """
        q = self.q_values(state)
        if not greedy and self.rng.random() < self.epsilon:
            if mask is not None:
                valid = np.flatnonzero(mask)
                return int(self.rng.choice(valid))
            return int(self.rng.integers(self.n_actions))
        return self._masked_argmax(q, mask)

    def policy_probabilities(
        self, state: int, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Epsilon-greedy action probabilities at ``state`` (used by Expected SARSA)."""
        q = self.q_values(state)
        probs = np.zeros(self.n_actions)
        if mask is not None:
            valid = np.flatnonzero(mask)
        else:
            valid = np.arange(self.n_actions)
        n_valid = valid.size
        # Greedy action among valid actions (deterministic tie-break to lowest index
        # is fine here because this only affects the expectation, not behaviour).
        greedy = valid[int(np.argmax(q[valid]))]
        probs[valid] = self.epsilon / n_valid
        probs[greedy] += 1.0 - self.epsilon
        return probs

    def greedy_policy(self) -> np.ndarray:
        """Return the deterministic greedy action for every state (n_states,)."""
        return np.argmax(self.greedy_table(), axis=1)

    # --------------------------------------------------------------------- #
    # Epsilon schedule
    # --------------------------------------------------------------------- #
    def decay_epsilon(self, when: str) -> None:
        """Decay epsilon if the schedule fires at this point (``episode``/``step``)."""
        if when == self.decay_per:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def _new_table(self) -> np.ndarray:
        return np.full((self.n_states, self.n_actions), self.optimistic_init, dtype=np.float64)
