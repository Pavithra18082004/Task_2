"""
Plotting utilities for training and evaluation results.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _moving_average(data, window):
    result = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        result.append(float(np.mean(data[start: i + 1])))
    return result


def plot_reward_curve(rewards, path, title="Reward per Match", window=50):
    """Line plot of per-match reward with a moving-average overlay."""
    if not rewards:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    x  = range(len(rewards))
    ma = _moving_average(rewards, window)
    ax.plot(x, rewards, alpha=0.25, color="darkorange", linewidth=0.8, label="Reward")
    ax.plot(range(len(ma)), ma, color="darkorange", linewidth=2,
            label=f"MA-{window}")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Match")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_position_curve(positions, path, title="Finishing Position per Match", window=50):
    """Line plot of finishing position (1=best) with moving-average overlay."""
    if not positions:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    x  = range(len(positions))
    ma = _moving_average(positions, window)
    ax.plot(x, positions, alpha=0.25, color="steelblue", linewidth=0.8, label="Position")
    ax.plot(range(len(ma)), ma, color="steelblue", linewidth=2,
            label=f"MA-{window}")
    ax.set_xlabel("Match")
    ax.set_ylabel("Position (1 = 1st place)")
    ax.set_title(title)
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loss_curve(actor_losses, critic_losses, path, title="Training Loss"):
    """Two-panel plot of actor and critic losses."""
    if not actor_losses:
        return
    x = range(len(actor_losses))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(x, actor_losses,  color="royalblue", linewidth=1.2)
    ax1.set_ylabel("Actor Loss")
    ax1.set_title(title)
    ax2.plot(x, critic_losses, color="tomato", linewidth=1.2)
    ax2.set_ylabel("Critic Loss")
    ax2.set_xlabel("Match")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_win_rate_curve(win_flags, path, title="Win Rate", window=50):
    """Moving-average win rate plot."""
    if not win_flags:
        return
    ma = _moving_average(win_flags, window)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(ma)), ma, color="seagreen", linewidth=2)
    ax.axhline(0.25, color="grey", linewidth=0.8, linestyle="--", label="Random baseline (25%)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Match")
    ax.set_ylabel("Win Rate")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_position_histogram(positions, path, title="Position Distribution"):
    """Bar chart of how often the agent finished in each position."""
    if not positions:
        return
    counts = [positions.count(i) for i in range(1, 5)]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([1, 2, 3, 4], counts, color=["gold", "silver", "#cd7f32", "lightcoral"])
    ax.set_xlabel("Finishing Position")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1st (Chef)", "2nd (Sous-chef)", "3rd (Waiter)", "4th (Dishwasher)"])
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(count), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison_bar(results_dict, metric, path, title="Comparison"):
    """Bar chart comparing a metric across multiple experiments."""
    if not results_dict:
        return
    names  = list(results_dict.keys())
    values = [results_dict[n][metric] for n in names]
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.5), 4))
    ax.bar(names, values, color="steelblue")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
