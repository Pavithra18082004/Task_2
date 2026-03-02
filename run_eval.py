#!/usr/bin/env python3
"""
run_eval.py — Entry point for evaluating a trained PPO agent.

Usage
-----
    python run_eval.py [--config configs/config.yaml] [--model outputs/<exp>/models/ppo_agent]

The script:
  1. Loads the configuration from a YAML file.
  2. Loads the saved model weights.
  3. Runs evaluation matches (inference only) via training.evaluator.evaluate().
  4. Saves an evaluation log CSV, summary CSV, and evaluation plots to
     outputs/<experiment_id>_eval/.

Environment requirement
-----------------------
The Chef's Hat Gym source directory must be on PYTHONPATH, e.g.:
    export PYTHONPATH=/path/to/ChefsHatGYM/src:$PYTHONPATH
"""

import argparse
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_chefs_hat = os.environ.get("CHEFS_HAT_SRC", "/home/ubuntu/ChefsHatGYM/src")
if os.path.isdir(_chefs_hat):
    sys.path.insert(0, _chefs_hat)

from training.evaluator import evaluate


def main():
    parser = argparse.ArgumentParser(description="Evaluate PPO agent on Chef's Hat")
    parser.add_argument(
        "--config", default="configs/config.yaml",
        help="Path to the YAML configuration file"
    )
    parser.add_argument(
        "--model", default=None,
        help="Path prefix for saved model weights (no extension). "
             "Defaults to outputs/<experiment_id>/models/ppo_agent"
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    exp_id = config["experiment"]["experiment_id"]
    model_path = args.model or os.path.join("outputs", exp_id, "models", "ppo_agent")

    print(f"[run_eval] Experiment : {exp_id}")
    print(f"[run_eval] Model path : {model_path}")
    print(f"[run_eval] Eval matches: {config['training']['eval_matches']}")

    results = evaluate(config, model_path)

    print("\n[run_eval] Results:")
    print(f"  Average reward : {results['avg_reward']:.4f}")
    print(f"  Win rate       : {results['win_rate']:.4f}")
    print(f"  Position counts: {results['position_counts']}")


if __name__ == "__main__":
    main()
