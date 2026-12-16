"""Part B: Deep Q-Network agent.

Components (kept deliberately simple):
  * QNetwork       small neural network that estimates the value of each action
  * ReplayBuffer   stores past experience; training samples random batches from it
  * DQNAgent       epsilon-greedy action choice, learning step, save/load
  * target network a slowly-updated copy of the network that makes learning stable

Other parts of the project only use:
    agent = DQNAgent.load("models/dqn.pt")
    action = agent.act(state, epsilon=0.0)
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM = 8
N_ACTIONS = 4
DEFAULTS = dict(hidden=128, lr=5e-4, gamma=0.99, batch_size=64, buffer_size=100_000, tau=0.005)


class QNetwork(nn.Module):
    """8 state numbers -> 128 -> 128 -> 4 action values."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(STATE_DIM, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, N_ACTIONS)

    def forward(self, x):
        return self.out(F.relu(self.fc2(F.relu(self.fc1(x)))))


class ReplayBuffer:
    """Fixed-size memory of (state, action, reward, next_state, done)."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.s = np.zeros((capacity, STATE_DIM), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, STATE_DIM), dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, s, a, r, s2, done):
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]),
                torch.from_numpy(self.r[idx]), torch.from_numpy(self.s2[idx]),
                torch.from_numpy(self.d[idx]))

    def __len__(self):
        return self.size


class DQNAgent:
    def __init__(self, seed: int = 0, **overrides):
        self.cfg = {**DEFAULTS, **overrides}
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.q = QNetwork(self.cfg["hidden"])
        self.q_target = QNetwork(self.cfg["hidden"])
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.cfg["lr"])
        self.buffer = ReplayBuffer(self.cfg["buffer_size"])

    # --- acting ---------------------------------------------------------
    def act(self, state, epsilon: float = 0.0) -> int:
        """Epsilon-greedy: random action with probability epsilon, else the best known one."""
        if random.random() < epsilon:
            return random.randrange(N_ACTIONS)
        with torch.no_grad():
            q_values = self.q(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        return int(q_values.argmax(dim=1).item())

    # --- learning -------------------------------------------------------
    def remember(self, s, a, r, s2, done):
        self.buffer.add(s, a, r, s2, done)

    def learn(self):
        """One gradient step on a random batch from the replay buffer."""
        if len(self.buffer) < self.cfg["batch_size"]:
            return None
        s, a, r, s2, d = self.buffer.sample(self.cfg["batch_size"])
        with torch.no_grad():
            best_next = self.q_target(s2).max(dim=1).values
            target = r + self.cfg["gamma"] * best_next * (1.0 - d)
        current = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(current, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self._soft_update()
        return float(loss.item())

    def _soft_update(self):
        tau = self.cfg["tau"]
        for tp, p in zip(self.q_target.parameters(), self.q.parameters()):
            tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)

    # --- saving ---------------------------------------------------------
    def save(self, path: str):
        torch.save({"state_dict": self.q.state_dict(), "cfg": self.cfg}, path)

    @classmethod
    def load(cls, path: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(**{k: v for k, v in ckpt["cfg"].items() if k in ("hidden", "lr", "gamma", "batch_size", "buffer_size", "tau")})
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.q_target.load_state_dict(ckpt["state_dict"])
        agent.q.eval()
        return agent
