"""
Training loop for the PPO agent in the Chef's Hat Gym environment.

Uses the Chef's Hat Room API (local mode) to run matches between the PPO
agent and three RandomAgent opponents.  After every `log_interval` matches
the cumulative metrics are appended to a CSV file.  The model is saved
every `save_interval` matches and at the end of training.
"""

import os
import sys
import asyncio
import csv

import numpy as np

# Chef's Hat Gym imports (resolved via PYTHONPATH)
from rooms.room import Room
from agents.random_agent import RandomAgent

from ppo.ppo_agent import PPOAgent
from utils.plotting import (
    plot_reward_curve,
    plot_position_curve,
    plot_loss_curve,
    plot_win_rate_curve,
)


def train(config: dict) -> PPOAgent:
    """Run the full training loop and return the trained agent."""
    exp_id        = config["experiment"]["experiment_id"]
    num_matches   = config["training"]["num_matches"]
    save_interval = config["training"]["save_interval"]
    log_interval  = config["training"]["log_interval"]
    seed          = config["experiment"]["seed"]

    np.random.seed(seed)

    out_dir     = os.path.join("outputs", exp_id)
    model_dir   = os.path.join(out_dir, "models")
    log_dir     = os.path.join(out_dir, "logs")
    plot_dir    = os.path.join(out_dir, "plots")
    for d in [model_dir, log_dir, plot_dir]:
        os.makedirs(d, exist_ok=True)

    log_path = os.path.join(log_dir, "training_log.csv")

    # ------------------------------------------------------------------ #
    # Build Room and connect agents                                        #
    # ------------------------------------------------------------------ #
    room = Room(
        run_remote_room=False,
        room_name=f"PPO_Train_{exp_id}",
        max_matches=num_matches,
        output_folder=out_dir,
        save_game_dataset=True,
        save_logs_game=False,
        save_logs_room=True,
    )

    ppo_agent = PPOAgent(
        name="PPO_Agent",
        config=config,
        log_directory=room.room_dir,
        verbose_console=False,
    )
    random_agents = [
        RandomAgent(
            name=f"Random_{i}",
            log_directory=room.room_dir,
            verbose_log=False,
        )
        for i in range(3)
    ]

    room.connect_player(ppo_agent)
    for ra in random_agents:
        room.connect_player(ra)

    # ------------------------------------------------------------------ #
    # Run matches                                                          #
    # ------------------------------------------------------------------ #
    print(f"[Trainer] Starting training: {num_matches} matches — experiment '{exp_id}'")
    asyncio.run(room.run())

    # ------------------------------------------------------------------ #
    # Save model                                                           #
    # ------------------------------------------------------------------ #
    model_path = os.path.join(model_dir, "ppo_agent")
    ppo_agent.save_models(model_path)
    print(f"[Trainer] Model saved to {model_path}")

    # ------------------------------------------------------------------ #
    # Write training log CSV                                               #
    # ------------------------------------------------------------------ #
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["match", "position", "reward", "actor_loss", "critic_loss"])
        for i, (pos, rew) in enumerate(zip(ppo_agent.positions, ppo_agent.rewards)):
            a_loss = ppo_agent.actor_losses[i]  if i < len(ppo_agent.actor_losses)  else ""
            c_loss = ppo_agent.critic_losses[i] if i < len(ppo_agent.critic_losses) else ""
            writer.writerow([i + 1, pos, rew, a_loss, c_loss])
    print(f"[Trainer] Training log saved to {log_path}")

    # ------------------------------------------------------------------ #
    # Generate plots                                                       #
    # ------------------------------------------------------------------ #
    plot_reward_curve(
        ppo_agent.rewards,
        os.path.join(plot_dir, "reward_curve_episode.png"),
        title=f"{exp_id} — Reward per Match",
    )
    plot_position_curve(
        ppo_agent.positions,
        os.path.join(plot_dir, "position_curve.png"),
        title=f"{exp_id} — Finishing Position per Match",
    )
    plot_loss_curve(
        ppo_agent.actor_losses,
        ppo_agent.critic_losses,
        os.path.join(plot_dir, "training_loss.png"),
        title=f"{exp_id} — PPO Training Loss",
    )
    win_flags = [1 if p == 1 else 0 for p in ppo_agent.positions]
    plot_win_rate_curve(
        win_flags,
        os.path.join(plot_dir, "winrate_curve.png"),
        title=f"{exp_id} — Win Rate (MA-50)",
    )
    print(f"[Trainer] Plots saved to {plot_dir}")

    return ppo_agent
