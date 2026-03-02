"""
Evaluation loop for the trained PPO agent.

Runs `eval_matches` matches in inference mode (no gradient updates) against
three RandomAgent opponents and records finishing positions, rewards, and
win rate.  Produces a summary CSV and evaluation plots.
"""

import os
import asyncio
import csv

import numpy as np

from rooms.room import Room
from agents.random_agent import RandomAgent

from ppo.ppo_agent import PPOAgent
from utils.plotting import (
    plot_reward_curve,
    plot_position_curve,
    plot_win_rate_curve,
    plot_position_histogram,
)


def evaluate(config: dict, model_path: str) -> dict:
    """Load a trained model and evaluate it.

    Parameters
    ----------
    config     : experiment configuration dict
    model_path : path prefix used when saving model weights (no extension)

    Returns
    -------
    results dict with keys: avg_reward, win_rate, position_counts
    """
    exp_id      = config["experiment"]["experiment_id"]
    eval_matches = config["training"]["eval_matches"]
    seed         = config["experiment"]["seed"]

    np.random.seed(seed + 1)   # different seed from training

    out_dir  = os.path.join("outputs", f"{exp_id}_eval")
    log_dir  = os.path.join(out_dir, "logs")
    plot_dir = os.path.join(out_dir, "plots")
    for d in [log_dir, plot_dir]:
        os.makedirs(d, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Build Room and connect agents                                        #
    # ------------------------------------------------------------------ #
    room = Room(
        run_remote_room=False,
        room_name=f"PPO_Eval_{exp_id}",
        max_matches=eval_matches,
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
    ppo_agent.load_models(model_path)
    ppo_agent.training = False   # inference mode — no PPO updates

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
    # Run evaluation matches                                               #
    # ------------------------------------------------------------------ #
    print(f"[Evaluator] Evaluating: {eval_matches} matches — experiment '{exp_id}'")
    asyncio.run(room.run())

    # ------------------------------------------------------------------ #
    # Compute summary statistics                                           #
    # ------------------------------------------------------------------ #
    positions = ppo_agent.positions
    rewards   = ppo_agent.rewards

    avg_reward = float(np.mean(rewards)) if rewards else 0.0
    win_rate   = float(np.mean([1 if p == 1 else 0 for p in positions])) if positions else 0.0
    pos_counts = {i: positions.count(i) for i in range(1, 5)}

    print(f"[Evaluator] Average reward : {avg_reward:.4f}")
    print(f"[Evaluator] Win rate       : {win_rate:.4f}")
    print(f"[Evaluator] Position counts: {pos_counts}")

    # ------------------------------------------------------------------ #
    # Write evaluation log                                                 #
    # ------------------------------------------------------------------ #
    log_path = os.path.join(log_dir, "evaluation_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["match", "position", "reward"])
        for i, (pos, rew) in enumerate(zip(positions, rewards)):
            writer.writerow([i + 1, pos, rew])

    summary_path = os.path.join(log_dir, "evaluation_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment_id", "eval_matches", "avg_reward", "win_rate",
                         "pos_1", "pos_2", "pos_3", "pos_4"])
        writer.writerow([
            exp_id, eval_matches, avg_reward, win_rate,
            pos_counts[1], pos_counts[2], pos_counts[3], pos_counts[4],
        ])
    print(f"[Evaluator] Summary saved to {summary_path}")

    # ------------------------------------------------------------------ #
    # Evaluation plots                                                     #
    # ------------------------------------------------------------------ #
    plot_reward_curve(
        rewards,
        os.path.join(plot_dir, "eval_reward_curve.png"),
        title=f"{exp_id} (eval) — Reward per Match",
        window=20,
    )
    plot_position_curve(
        positions,
        os.path.join(plot_dir, "eval_position_curve.png"),
        title=f"{exp_id} (eval) — Finishing Position per Match",
    )
    win_flags = [1 if p == 1 else 0 for p in positions]
    plot_win_rate_curve(
        win_flags,
        os.path.join(plot_dir, "eval_winrate_curve.png"),
        title=f"{exp_id} (eval) — Win Rate (MA-20)",
        window=20,
    )
    plot_position_histogram(
        positions,
        os.path.join(plot_dir, "eval_position_histogram.png"),
        title=f"{exp_id} (eval) — Position Distribution",
    )
    print(f"[Evaluator] Plots saved to {plot_dir}")

    return {
        "avg_reward":      avg_reward,
        "win_rate":        win_rate,
        "position_counts": pos_counts,
    }
