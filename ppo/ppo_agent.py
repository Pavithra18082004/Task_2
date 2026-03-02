"""
PPO Agent for the Chef's Hat Gym environment.

Implements Proximal Policy Optimisation (Schulman et al., 2017) with:
  - Generalised Advantage Estimation (GAE)
  - Clipped surrogate objective
  - Entropy bonus for exploration
  - Action masking to enforce game rules
  - Variant 6: optional Generative AI Augmentation of the action prior

The agent conforms to the BaseAgent interface defined in the Chef's Hat Gym
so that it can be plugged directly into a Room without modification.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam

# Chef's Hat Gym base class (resolved via PYTHONPATH)
from agents.base_agent import BaseAgent

from ppo.model import build_actor_network, build_critic_network
from ppo.replay_buffer import RolloutBuffer
from utils.llm_augmentation import get_llm_action_prior


class PPOAgent(BaseAgent):
    """Proximal Policy Optimisation agent with optional LLM augmentation."""

    # State: 17 hand slots + 11 board slots = 28 features
    STATE_SIZE  = 28
    ACTION_SIZE = 200

    def __init__(
        self,
        name: str,
        config: dict,
        log_directory: str = "",
        verbose_console: bool = False,
    ):
        super().__init__(name, log_directory=log_directory, verbose_console=verbose_console)

        cfg_ppo = config["ppo"]
        cfg_exp = config["experiment"]

        self.gamma       = cfg_ppo["gamma"]
        self.gae_lambda  = cfg_ppo["gae_lambda"]
        self.clip_eps    = cfg_ppo["clip_epsilon"]
        self.ppo_epochs  = cfg_ppo["ppo_epochs"]
        self.batch_size  = cfg_ppo["mini_batch_size"]
        self.ent_coef    = cfg_ppo["entropy_beta"]
        self.vf_coef     = cfg_ppo["value_loss_coef"]
        self.lr          = cfg_ppo["learning_rate"]

        self.use_llm     = cfg_exp.get("use_generative_augmentation", False)
        self.llm_key     = cfg_exp.get("llm_api_key", "")
        self.llm_model   = cfg_exp.get("llm_model", "gpt-4.1-mini")

        # Build networks
        self.actor  = build_actor_network(self.STATE_SIZE, self.ACTION_SIZE)
        self.critic = build_critic_network(self.STATE_SIZE)
        self.actor_opt  = Adam(learning_rate=self.lr)
        self.critic_opt = Adam(learning_rate=self.lr)

        self.buffer = RolloutBuffer(batch_size=self.batch_size)

        # Populated by update_game_start
        self.all_actions: list = []

        # Mode flag
        self.training: bool = True

        # Metrics tracked across matches
        self.positions:    list = []   # finishing position per match (1–4)
        self.rewards:      list = []   # reward per match
        self.actor_losses: list = []
        self.critic_losses: list = []

    # ------------------------------------------------------------------
    # Chef's Hat Gym interface callbacks
    # ------------------------------------------------------------------

    def update_game_start(self, payload: dict):
        """Called once per game; populates the action lookup table."""
        self.all_actions = list(payload["actions"].values())

    def request_action(self, observations: dict) -> int:
        """Select an action given the current observation dict."""
        state, action_mask = self._parse_observation(observations)
        action, old_probs, value = self._select_action(state, action_mask)

        if self.training:
            self.buffer.store(state, action, old_probs, value, 0.0, False, action_mask)

        return int(action)

    def update_match_over(self, payload: dict):
        """Called at the end of each match; triggers a PPO update."""
        reward, place = self._compute_reward(payload)

        self.positions.append(place)
        self.rewards.append(reward)

        if not self.training or len(self.buffer) == 0:
            self.buffer.clear()
            return

        # Back-fill the terminal reward into the last stored transition
        self.buffer.rewards[-1] = reward
        self.buffer.dones[-1]   = True

        a_loss, c_loss = self._learn()
        self.actor_losses.append(a_loss)
        self.critic_losses.append(c_loss)
        self.buffer.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_observation(self, obs: dict):
        hand  = np.array(obs["hand"],  dtype=np.float32).flatten() / 13.0
        board = np.array(obs["board"], dtype=np.float32).flatten() / 13.0
        state = np.concatenate([hand, board])  # shape (28,)

        legal_values = list(obs["possible_actions"])
        action_mask  = np.zeros(self.ACTION_SIZE, dtype=np.float32)
        for val in legal_values:
            if val in self.all_actions:
                action_mask[self.all_actions.index(val)] = 1.0
        # Safety: if mask is all zeros, allow pass (index 199)
        if action_mask.sum() == 0:
            action_mask[199] = 1.0

        return state, action_mask

    def _select_action(self, state: np.ndarray, action_mask: np.ndarray):
        s = state[np.newaxis, :]          # (1, 28)
        m = action_mask[np.newaxis, :]    # (1, 200)

        probs = self.actor([s, m], training=False).numpy()[0]  # (200,)

        # --- Variant 6: blend with LLM prior ---
        if self.use_llm:
            llm_prior = get_llm_action_prior(
                state, action_mask, self.all_actions,
                self.llm_key, self.llm_model
            )
            probs = probs * llm_prior
            total = probs.sum()
            probs = probs / total if total > 0 else action_mask / action_mask.sum()

        # Sample from the distribution
        legal = np.where(action_mask == 1)[0]
        legal_probs = probs[legal]
        legal_probs = np.clip(legal_probs, 0, None)
        s_total = legal_probs.sum()
        if s_total <= 0:
            legal_probs = np.ones(len(legal)) / len(legal)
        else:
            legal_probs /= s_total

        action = np.random.choice(legal, p=legal_probs)
        value  = self.critic(s, training=False).numpy()[0, 0]

        return action, probs, value

    def _compute_reward(self, payload: dict):
        finishing_order = payload.get("finishing_order", [])
        try:
            place = finishing_order.index(self.name) + 1
        except ValueError:
            place = 4
        # Reward shaping: +3 for 1st, +1 for 2nd, -0.5 for 3rd, -1 for 4th
        reward_map = {1: 3.0, 2: 1.0, 3: -0.5, 4: -1.0}
        return reward_map.get(place, 0.0), place

    def _compute_gae(self, rewards, values, dones):
        """Generalised Advantage Estimation."""
        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_val = values[t + 1] if t + 1 < n else 0.0
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def _learn(self):
        (states, actions, old_probs_full,
         values, rewards, dones, masks, batches) = self.buffer.generate_batches()

        advantages, returns = self._compute_gae(rewards, values, dones)
        # Normalise advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_actor_loss  = 0.0
        total_critic_loss = 0.0
        n_updates = 0

        for _ in range(self.ppo_epochs):
            for batch in batches:
                s  = tf.constant(states[batch],             dtype=tf.float32)
                a  = tf.constant(actions[batch],            dtype=tf.int32)
                op = tf.constant(old_probs_full[batch],     dtype=tf.float32)
                adv= tf.constant(advantages[batch],         dtype=tf.float32)
                ret= tf.constant(returns[batch],            dtype=tf.float32)
                mk = tf.constant(masks[batch],              dtype=tf.float32)

                with tf.GradientTape(persistent=True) as tape:
                    new_probs    = self.actor([s, mk], training=True)   # (B, 200)
                    critic_vals  = tf.squeeze(self.critic(s, training=True), axis=1)  # (B,)

                    # Gather log-probs of taken actions
                    idx = tf.stack([tf.range(tf.shape(a)[0]), a], axis=1)
                    new_log_p = tf.math.log(tf.gather_nd(new_probs, idx) + 1e-8)
                    old_log_p = tf.math.log(tf.gather_nd(op, idx) + 1e-8)

                    ratio = tf.exp(new_log_p - old_log_p)
                    surr1 = ratio * adv
                    surr2 = tf.clip_by_value(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv
                    actor_loss  = -tf.reduce_mean(tf.minimum(surr1, surr2))

                    critic_loss = tf.reduce_mean(tf.square(ret - critic_vals))

                    entropy = -tf.reduce_mean(
                        tf.reduce_sum(new_probs * tf.math.log(new_probs + 1e-8), axis=-1)
                    )

                    total_loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy

                actor_grads  = tape.gradient(total_loss, self.actor.trainable_variables)
                critic_grads = tape.gradient(total_loss, self.critic.trainable_variables)
                del tape

                self.actor_opt.apply_gradients(
                    zip(actor_grads, self.actor.trainable_variables))
                self.critic_opt.apply_gradients(
                    zip(critic_grads, self.critic.trainable_variables))

                total_actor_loss  += float(actor_loss)
                total_critic_loss += float(critic_loss)
                n_updates += 1

        avg_a = total_actor_loss  / max(n_updates, 1)
        avg_c = total_critic_loss / max(n_updates, 1)
        return avg_a, avg_c

    # ------------------------------------------------------------------
    # Model persistence
    # ------------------------------------------------------------------

    def save_models(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self.actor.save_weights(f"{path}_actor.weights.h5")
        self.critic.save_weights(f"{path}_critic.weights.h5")

    def load_models(self, path: str):
        self.actor.load_weights(f"{path}_actor.weights.h5")
        self.critic.load_weights(f"{path}_critic.weights.h5")

    # ------------------------------------------------------------------
    # Plotting helpers (called externally after training)
    # ------------------------------------------------------------------

    def plot_positions(self, path: str):
        import matplotlib.pyplot as plt
        if not self.positions:
            return
        x = range(len(self.positions))
        ma = _moving_average(self.positions, 50)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x, self.positions, alpha=0.3, color="steelblue", label="Position")
        ax.plot(range(len(ma)), ma, color="steelblue", linewidth=2, label="MA-50")
        ax.set_xlabel("Match")
        ax.set_ylabel("Finishing Position (1 = best)")
        ax.set_title("PPO Agent — Finishing Position per Match")
        ax.invert_yaxis()
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_rewards(self, path: str):
        import matplotlib.pyplot as plt
        if not self.rewards:
            return
        x = range(len(self.rewards))
        ma = _moving_average(self.rewards, 50)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x, self.rewards, alpha=0.3, color="darkorange", label="Reward")
        ax.plot(range(len(ma)), ma, color="darkorange", linewidth=2, label="MA-50")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Match")
        ax.set_ylabel("Reward")
        ax.set_title("PPO Agent — Reward per Match")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_losses(self, path: str):
        import matplotlib.pyplot as plt
        if not self.actor_losses:
            return
        x = range(len(self.actor_losses))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        ax1.plot(x, self.actor_losses,  color="royalblue")
        ax1.set_ylabel("Actor Loss")
        ax1.set_title("PPO Training Losses")
        ax2.plot(x, self.critic_losses, color="tomato")
        ax2.set_ylabel("Critic Loss")
        ax2.set_xlabel("Match")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _moving_average(data, window):
    result = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        result.append(np.mean(data[start: i + 1]))
    return result
