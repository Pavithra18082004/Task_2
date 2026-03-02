#!/usr/bin/env python3
"""
run_train.py — Entry point for training the PPO agent.

Usage
-----
    python run_train.py [--config configs/config.yaml]

The script:
  1. Loads the configuration from a YAML file.
  2. Runs the training loop via training.trainer.train().
  3. Saves the trained model, training log CSV, and all plots to
     outputs/<experiment_id>/.

Environment requirement
-----------------------
The Chef's Hat Gym source directory must be on PYTHONPATH, e.g.:
    export PYTHONPATH=/path/to/ChefsHatGYM/src:$PYTHONPATH
"""

import argparse
import os
import sys
import yaml

# Ensure the project root is on sys.path so local packages resolve correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Add Chef's Hat Gym source — adjust path if installed differently
_chefs_hat = os.environ.get("CHEFS_HAT_SRC", "/home/ubuntu/ChefsHatGYM/src")
if os.path.isdir(_chefs_hat):
    sys.path.insert(0, _chefs_hat)

from training.trainer import train
from utils.metrics import summarise_training, print_summary


def main():
    parser = argparse.ArgumentParser(description="Train PPO agent on Chef's Hat")
    parser.add_argument(
        "--config", default="configs/config.yaml",
        help="Path to the YAML configuration file (default: configs/config.yaml)"
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print(f"[run_train] Experiment : {config['experiment']['experiment_id']}")
    print(f"[run_train] Matches    : {config['training']['num_matches']}")
    print(f"[run_train] LLM augment: {config['experiment']['use_generative_augmentation']}")

    agent = train(config)

    # Print a quick summary
    log_path = os.path.join(
        "outputs", config["experiment"]["experiment_id"], "logs", "training_log.csv"
    )
    summary = summarise_training(log_path)
    print_summary(summary, label="Training Summary")


if __name__ == "__main__":
    main()
