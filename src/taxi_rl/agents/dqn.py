"""Optional Deep Q-Network (DQN) for Taxi.

States are one-hot encoded (500-d) and fed to a small MLP.  Includes the standard
DQN ingredients: experience replay, a periodically-synced target network and an
epsilon-greedy schedule.  Action masking is supported both for behaviour and for
the bootstrap target.

``torch`` is imported lazily so that the rest of the package works without it.
The agent exposes ``q_values`` / ``greedy_table`` so it plugs into the shared
evaluation code exactly like a tabular agent.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class DQNHyperparameters:
    gamma: float = 0.99
    lr: float = 5e-4
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.9995      # per-episode
    buffer_size: int = 100_000
    batch_size: int = 128
    hidden: int = 128
    target_sync: int = 500             # gradient steps between target syncs
    learn_start: int = 1_000           # warmup transitions before learning
    train_freq: int = 1                # env steps per gradient step


def _one_hot_batch(states, n_states, torch, device):
    x = torch.zeros((len(states), n_states), device=device)
    x[torch.arange(len(states)), torch.as_tensor(states, device=device)] = 1.0
    return x


class DQNAgent:
    """A minimal but complete DQN agent."""

    on_policy = False

    def __init__(self, n_states: int, n_actions: int,
                 hp: Optional[DQNHyperparameters] = None,
                 seed: int = 0, device: Optional[str] = None) -> None:
        import torch
        import torch.nn as nn

        self.torch = torch
        self.n_states = n_states
        self.n_actions = n_actions
        self.hp = hp or DQNHyperparameters()
        self.epsilon = self.hp.epsilon_start
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        def mlp():
            return nn.Sequential(
                nn.Linear(n_states, self.hp.hidden), nn.ReLU(),
                nn.Linear(self.hp.hidden, self.hp.hidden), nn.ReLU(),
                nn.Linear(self.hp.hidden, n_actions),
            ).to(self.device)

        self.policy_net = mlp()
        self.target_net = mlp()
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.hp.lr)
        self.buffer: deque = deque(maxlen=self.hp.buffer_size)
        self._grad_steps = 0

    # ------------------------------------------------------------------ #
    # Policy / value access (mirrors the tabular interface)
    # ------------------------------------------------------------------ #
    def q_values(self, state: int) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            x = _one_hot_batch([state], self.n_states, torch, self.device)
            return self.policy_net(x).cpu().numpy()[0]

    def greedy_table(self) -> np.ndarray:
        """Evaluate the network on all states to obtain a (n_states, n_actions) table."""
        torch = self.torch
        with torch.no_grad():
            x = _one_hot_batch(list(range(self.n_states)), self.n_states, torch, self.device)
            return self.policy_net(x).cpu().numpy()

    def greedy_policy(self) -> np.ndarray:
        return np.argmax(self.greedy_table(), axis=1)

    def select_action(self, state: int, mask: Optional[np.ndarray] = None,
                      greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            if mask is not None:
                return int(self.rng.choice(np.flatnonzero(mask)))
            return int(self.rng.integers(self.n_actions))
        q = self.q_values(state)
        if mask is not None:
            q = np.where(mask > 0, q, -np.inf)
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best)) if best.size > 1 else int(best[0])

    def decay_epsilon(self, when: str = "episode") -> None:
        if when == "episode":
            self.epsilon = max(self.hp.epsilon_min, self.epsilon * self.hp.epsilon_decay)

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def remember(self, s, a, r, ns, done, next_mask):
        self.buffer.append((s, a, r, ns, float(done), next_mask))

    def learn(self) -> Optional[float]:
        torch = self.torch
        if len(self.buffer) < max(self.hp.batch_size, self.hp.learn_start):
            return None
        idx = self.rng.integers(0, len(self.buffer), size=self.hp.batch_size)
        batch = [self.buffer[i] for i in idx]
        s, a, r, ns, done, masks = zip(*batch)

        states = _one_hot_batch(s, self.n_states, torch, self.device)
        next_states = _one_hot_batch(ns, self.n_states, torch, self.device)
        actions = torch.as_tensor(a, device=self.device, dtype=torch.long)
        rewards = torch.as_tensor(r, device=self.device, dtype=torch.float32)
        dones = torch.as_tensor(done, device=self.device, dtype=torch.float32)

        q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states)
            mask_arr = np.stack([m if m is not None else np.ones(self.n_actions)
                                 for m in masks])
            mask_t = torch.as_tensor(mask_arr, device=self.device, dtype=torch.float32)
            next_q = next_q.masked_fill(mask_t == 0, -1e9)
            max_next = next_q.max(dim=1).values
            target = rewards + self.hp.gamma * max_next * (1.0 - dones)

        loss = torch.nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self._grad_steps += 1
        if self._grad_steps % self.hp.target_sync == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return float(loss.item())
