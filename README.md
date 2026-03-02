# 7043SCN — Task 2: Reinforcement Learning on Chef's Hat

**Student ID:** 16392760  
**Variant:** 6 — Generative AI Augmentation (16392760 mod 7 = 6)  
**Algorithm:** Proximal Policy Optimisation (PPO)  
**Environment:** Chef's Hat Card Game Gym ([ChefsHatGYM](https://github.com/pablovin/ChefsHatGYM))

---

## Project Overview

This project implements a Proximal Policy Optimisation (PPO) agent that learns to play the Chef's Hat card game against three random opponents. The agent is trained using the Chef's Hat Gym environment and evaluated on a held-out set of matches.

**Variant 6 — Generative AI Augmentation** extends the baseline PPO agent by optionally querying an OpenAI-compatible large language model (LLM) to obtain a soft prior over legal actions at each decision step. The LLM prior is blended with the PPO actor's probability distribution before sampling, biasing the agent towards moves that the language model considers strategically sound. This approach is inspired by knowledge-augmented RL methods such as those explored by Carta et al. (2023).

---

## Repository Structure

```
task2_project/
├── configs/
│   └── config.yaml              # All hyperparameters and experiment settings
├── agents/
│   ├── __init__.py
│   ├── model.py                 # Actor and Critic network definitions
│   ├── replay_buffer.py         # Rollout buffer for PPO
│   └── ppo_agent.py             # Main PPO agent (BaseAgent subclass)
├── training/
│   ├── __init__.py
│   ├── trainer.py               # Training loop
│   └── evaluator.py             # Evaluation loop
├── utils/
│   ├── __init__.py
│   ├── plotting.py              # Plot generation utilities
│   ├── metrics.py               # CSV log reading and summarisation
│   └── llm_augmentation.py      # Variant 6: LLM action prior
├── scripts/
│   └── self_check.py            # Verifies all required files are present
├── outputs/                     # Generated at runtime (not committed)
│   └── ppo_variant6_gen_ai/
│       ├── models/              # Saved model weights
│       ├── logs/                # Training and evaluation CSV logs
│       └── plots/               # All generated figures
├── run_train.py                 # Training entry point
├── run_eval.py                  # Evaluation entry point
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone Chef's Hat Gym

```bash
git clone https://github.com/pablovin/ChefsHatGYM
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set PYTHONPATH

```bash
export PYTHONPATH=/path/to/ChefsHatGYM/src:$PYTHONPATH
```

---

## Running the Experiments

### Training

```bash
python run_train.py --config configs/config.yaml
```

This will:
- Train the PPO agent for 1,000 matches against three random opponents.
- Save model weights to `outputs/ppo_variant6_gen_ai/models/`.
- Save a training log CSV to `outputs/ppo_variant6_gen_ai/logs/training_log.csv`.
- Generate training plots in `outputs/ppo_variant6_gen_ai/plots/`.

### Evaluation

```bash
python run_eval.py --config configs/config.yaml
```

This will:
- Load the saved model weights.
- Run 200 evaluation matches in inference mode.
- Save evaluation logs and plots to `outputs/ppo_variant6_gen_ai_eval/`.

### Self-check

```bash
python scripts/self_check.py
```

Verifies that all required source files and output artefacts are present.

---

## Enabling Generative AI Augmentation (Variant 6)

Edit `configs/config.yaml`:

```yaml
experiment:
  use_generative_augmentation: true
  llm_api_key: "sk-..."          # Your OpenAI API key
  llm_model: "gpt-4.1-mini"
```

When enabled, at each action step the agent sends the current hand and board state to the LLM, which returns preference scores for each legal action. These scores are normalised and blended with the PPO actor's output (30% LLM prior, 70% PPO policy by default). If the API call fails for any reason, the agent falls back to a uniform prior over legal moves, ensuring graceful degradation.

---

## Algorithm Details

| Component | Details |
|---|---|
| Algorithm | Proximal Policy Optimisation (PPO-Clip) |
| State space | 28-dimensional vector: 17 hand slots + 11 board slots, normalised by 13 |
| Action space | 200 discrete actions (all possible card combinations + pass) |
| Actor network | 2 × Dense(256, ReLU) → masked softmax over 200 actions |
| Critic network | 2 × Dense(256, ReLU) → scalar value V(s) |
| Advantage estimation | Generalised Advantage Estimation (GAE, λ=0.95) |
| Clipping | ε = 0.2 |
| Entropy bonus | β = 0.01 |
| Value loss coefficient | 0.5 |
| Learning rate | 3 × 10⁻⁴ (Adam) |
| PPO epochs per update | 4 |
| Mini-batch size | 64 |
| Reward shaping | +3 (1st), +1 (2nd), −0.5 (3rd), −1 (4th) |

---

## Generated Outputs

After running training and evaluation, the following files are produced:

| File | Description |
|---|---|
| `outputs/.../models/ppo_agent_actor.weights.h5` | Saved actor network weights |
| `outputs/.../models/ppo_agent_critic.weights.h5` | Saved critic network weights |
| `outputs/.../logs/training_log.csv` | Per-match position, reward, and loss |
| `outputs/.../plots/reward_curve_episode.png` | Reward per match with MA-50 |
| `outputs/.../plots/position_curve.png` | Finishing position per match |
| `outputs/.../plots/training_loss.png` | Actor and critic loss curves |
| `outputs/.../plots/winrate_curve.png` | Rolling win rate (MA-50) |
| `outputs/..._eval/logs/evaluation_summary.csv` | Aggregate evaluation statistics |
| `outputs/..._eval/plots/eval_position_histogram.png` | Position distribution bar chart |

---

## References

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
- Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2015). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. arXiv:1506.02438.
- Carta, T., Romac, C., Wolf, T., Lamprier, S., Sigaud, O., & Oudeyer, P.-Y. (2023). *Grounding Large Language Models in Interactive Environments with Online Reinforcement Learning*. ICML 2023.
- Barros, P., Yalçın, Ö. N., Tanevska, A., & Sciutti, A. (2021). *Incorporating Rivalry in Reinforcement Learning for a Competitive Game*. Neural Networks.
