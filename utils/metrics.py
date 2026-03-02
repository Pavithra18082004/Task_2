"""
Metrics helpers — convenience functions for reading and summarising
training/evaluation CSV logs.
"""

import os
import csv
import numpy as np


def read_training_log(path: str) -> dict:
    """Read a training_log.csv and return column lists."""
    data = {"match": [], "position": [], "reward": [], "actor_loss": [], "critic_loss": []}
    if not os.path.exists(path):
        return data
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data["match"].append(int(row["match"]))
            data["position"].append(int(row["position"]))
            data["reward"].append(float(row["reward"]))
            data["actor_loss"].append(float(row["actor_loss"]) if row["actor_loss"] else None)
            data["critic_loss"].append(float(row["critic_loss"]) if row["critic_loss"] else None)
    return data


def summarise_training(log_path: str) -> dict:
    """Return a summary dict from a training log CSV."""
    data = read_training_log(log_path)
    if not data["reward"]:
        return {}
    rewards   = data["reward"]
    positions = data["position"]
    return {
        "total_matches": len(rewards),
        "avg_reward":    float(np.mean(rewards)),
        "final_50_avg_reward": float(np.mean(rewards[-50:])) if len(rewards) >= 50 else float(np.mean(rewards)),
        "win_rate":      float(np.mean([1 if p == 1 else 0 for p in positions])),
        "avg_position":  float(np.mean(positions)),
    }


def print_summary(summary: dict, label: str = ""):
    """Pretty-print a summary dict."""
    header = f"=== {label} ===" if label else "=== Summary ==="
    print(header)
    for k, v in summary.items():
        print(f"  {k:<30}: {v:.4f}" if isinstance(v, float) else f"  {k:<30}: {v}")
    print()
