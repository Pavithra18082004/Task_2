#!/usr/bin/env python3
"""
self_check.py — Verifies that all required project files and output artefacts
are present and that the PPO agent can be instantiated correctly.

Run from the project root:
    python scripts/self_check.py

Exit code 0 = all checks passed.
Exit code 1 = one or more checks failed.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REQUIRED_SOURCE_FILES = [
    "configs/config.yaml",
    "ppo/__init__.py",
    "ppo/model.py",
    "ppo/replay_buffer.py",
    "ppo/ppo_agent.py",
    "training/__init__.py",
    "training/trainer.py",
    "training/evaluator.py",
    "utils/__init__.py",
    "utils/plotting.py",
    "utils/metrics.py",
    "utils/llm_augmentation.py",
    "run_train.py",
    "run_eval.py",
    "requirements.txt",
    "README.md",
]

REQUIRED_OUTPUT_FILES = [
    # Training outputs
    "outputs/ppo_variant6_gen_ai/logs/training_log.csv",
    "outputs/ppo_variant6_gen_ai/models/ppo_agent_actor.weights.h5",
    "outputs/ppo_variant6_gen_ai/models/ppo_agent_critic.weights.h5",
    "outputs/ppo_variant6_gen_ai/plots/reward_curve_episode.png",
    "outputs/ppo_variant6_gen_ai/plots/position_curve.png",
    "outputs/ppo_variant6_gen_ai/plots/training_loss.png",
    "outputs/ppo_variant6_gen_ai/plots/winrate_curve.png",
    # Evaluation outputs
    "outputs/ppo_variant6_gen_ai_eval/logs/evaluation_summary.csv",
    "outputs/ppo_variant6_gen_ai_eval/plots/eval_reward_curve.png",
    "outputs/ppo_variant6_gen_ai_eval/plots/eval_position_histogram.png",
]


def check_files(file_list, label):
    passed = True
    print(f"\n--- {label} ---")
    for path in file_list:
        exists = os.path.isfile(path)
        status = "OK  " if exists else "MISS"
        print(f"  [{status}] {path}")
        if not exists:
            passed = False
    return passed


def check_agent_instantiation():
    print("\n--- Agent instantiation ---")
    try:
        import yaml
        with open("configs/config.yaml") as f:
            config = yaml.safe_load(f)

        # Add ChefsHatGYM to path if available
        chefs_hat_src = os.environ.get("CHEFS_HAT_SRC", "/home/ubuntu/ChefsHatGYM/src")
        if os.path.isdir(chefs_hat_src):
            sys.path.insert(0, chefs_hat_src)

        from ppo.ppo_agent import PPOAgent
        agent = PPOAgent("test_agent", config, log_directory="", verbose_console=False)
        print("  [OK  ] PPOAgent instantiated successfully")
        print(f"  [OK  ] Actor  params: {agent.actor.count_params():,}")
        print(f"  [OK  ] Critic params: {agent.critic.count_params():,}")
        return True
    except Exception as exc:
        print(f"  [FAIL] {exc}")
        return False


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    all_passed = True
    all_passed &= check_files(REQUIRED_SOURCE_FILES, "Source files")
    all_passed &= check_files(REQUIRED_OUTPUT_FILES, "Output artefacts")
    all_passed &= check_agent_instantiation()

    print("\n" + ("=" * 50))
    if all_passed:
        print("All checks PASSED.")
        sys.exit(0)
    else:
        print("Some checks FAILED — see above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
