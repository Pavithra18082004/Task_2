"""
Rollout buffer for the PPO algorithm.

Stores transitions collected over one match and provides mini-batch
iterators for the PPO update step.
"""

import numpy as np


class RolloutBuffer:
    """Stores (s, a, pi_old, V, r, done, mask) tuples for one episode."""

    def __init__(self, batch_size: int = 64):
        self.batch_size = batch_size
        self.clear()

    # ------------------------------------------------------------------
    def store(self, state, action, old_probs, value, reward, done, mask):
        """Append a single transition."""
        self.states.append(state)
        self.actions.append(action)
        self.old_probs.append(old_probs)   # full probability vector
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)
        self.masks.append(mask)

    # ------------------------------------------------------------------
    def generate_batches(self):
        """Return shuffled mini-batches as numpy arrays."""
        n = len(self.states)
        indices = np.arange(n)
        np.random.shuffle(indices)
        batches = [indices[i: i + self.batch_size] for i in range(0, n, self.batch_size)]

        return (
            np.array(self.states,    dtype=np.float32),
            np.array(self.actions,   dtype=np.int32),
            np.array(self.old_probs, dtype=np.float32),
            np.array(self.values,    dtype=np.float32).flatten(),
            np.array(self.rewards,   dtype=np.float32),
            np.array(self.dones,     dtype=np.float32),
            np.array(self.masks,     dtype=np.float32),
            batches,
        )

    # ------------------------------------------------------------------
    def clear(self):
        self.states    = []
        self.actions   = []
        self.old_probs = []
        self.values    = []
        self.rewards   = []
        self.dones     = []
        self.masks     = []

    def __len__(self):
        return len(self.states)
