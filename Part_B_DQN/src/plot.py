"""Part B: learning-curve plot.

Usage:
    python src/plot.py                                       # plots logs/training.csv
    python src/plot.py --logs logs/training.csv logs/training_shaped.csv
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#2563a8", "#c2571a", "#3a8a4a"]


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r["reward"]) for r in rows]), np.array([float(r["epsilon"]) for r in rows])


def moving_average(x, w=100):
    return np.array([x[max(0, i - w + 1): i + 1].mean() for i in range(len(x))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", nargs="+", default=["logs/training.csv"])
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--out", default="plots/learning_curve.png")
    args = p.parse_args()
    labels = args.labels or [os.path.splitext(os.path.basename(p))[0].replace("training", "DQN").strip("_ ") or "DQN" for p in args.logs]

    fig, ax = plt.subplots(figsize=(9, 5))
    for path, label, color in zip(args.logs, labels, COLORS):
        reward, _ = read(path)
        ax.plot(reward, color=color, alpha=0.18, lw=1)
        ax.plot(moving_average(reward), color=color, lw=2.4, label=f"{label} (100-episode average)")
    ax.axhline(200, color="#555", ls="--", lw=1)
    ax.text(0.99, 200, "200 = solved", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=9, color="#555")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlabel("Episode (one landing attempt)")
    ax.set_ylabel("Total reward per episode")
    ax.set_title("DQN learning curve on LunarLander-v2")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
