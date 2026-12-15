"""Draws docs/architecture_diagram.png. Run from the repo root: python docs/make_diagram.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(13.4, 5.6))
ax.set_xlim(0, 13.4); ax.set_ylim(-0.3, 5.3); ax.axis("off")


def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=fc, ec="#333", lw=1.4))
    ax.text(x + w/2, y + h - 0.33, title, ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(x + w/2, y + (h - 0.55)/2, "\n".join(lines), ha="center", va="center", fontsize=9)


def arrow(p1, p2, color="#333", ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16, lw=1.6, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def label(x, y, t, color="#333"):
    ax.text(x, y, t, ha="center", va="center", fontsize=8.5, color=color, bbox=dict(fc="white", ec="none", pad=1.5))


ax.add_patch(FancyBboxPatch((0.2, 2.4), 7.9, 2.7, boxstyle="round,pad=0.05,rounding_size=0.2", fc="#f4f8fc", ec="#7a9cc6", lw=1.2, ls="--"))
ax.text(0.45, 4.85, "TRAINING SIDE (server / cloud)", fontsize=9.5, color="#4a6fa5", fontweight="bold", va="center")
box(0.5, 2.65, 2.3, 1.7, "Simulation", ["LunarLander-v2", "digital twin", "(reward shaping)"], "#e8f1fb")
box(3.4, 2.65, 2.2, 1.7, "Training Server", ["DQN training", "replay buffer", "evaluate.py gate"], "#e8f1fb")
box(6.0, 2.65, 1.9, 1.7, "Model Registry", ["versioned dqn.pt", "+ eval report", "rollback copy"], "#e8f1fb")

ax.add_patch(FancyBboxPatch((8.4, 0.2), 4.5, 4.9, boxstyle="round,pad=0.05,rounding_size=0.2", fc="#fbf6ee", ec="#c79a55", lw=1.2, ls="--"))
ax.text(8.65, 4.85, "ON THE DRONE (edge)", fontsize=9.5, color="#a0742a", fontweight="bold", va="center")
box(8.7, 2.65, 1.9, 1.7, "Policy Network", ["frozen weights", "inference only", "~ms per step"], "#fdf0dc")
box(10.95, 2.65, 1.7, 1.7, "Drone Controller", ["safety envelope", "e-stop + override"], "#fdf0dc")
box(10.95, 0.5, 1.7, 1.2, "Motors", ["thrusters"], "#fdf0dc")
box(8.7, 0.5, 1.9, 1.2, "Action Log", ["every decision", "+ who chose it"], "#fdf0dc")

box(4.4, 0.5, 3.0, 1.2, "Monitoring", ["success, crashes, fuel,", "duration, drift checks"], "#eaf5ea")
box(0.5, 0.5, 3.0, 1.2, "Human Operator", ["decides on retraining,", "can stop any landing"], "#fbe9e9")

arrow((2.8, 3.5), (3.4, 3.5))
arrow((5.6, 3.5), (6.0, 3.5))
arrow((7.9, 3.5), (8.7, 3.5), "#a0742a"); label(8.3, 3.95, "approved\nmodel", "#a0742a")
arrow((10.6, 3.5), (10.95, 3.5))
arrow((11.8, 2.65), (11.8, 1.7))
arrow((10.95, 2.9), (10.0, 1.7))
arrow((8.7, 1.1), (7.4, 1.1)); label(8.05, 1.35, "logs")
arrow((5.9, 1.7), (4.9, 2.65), "#4a8a4a"); label(5.55, 2.15, "retrain\ntrigger", "#4a8a4a")
arrow((4.4, 1.1), (3.5, 1.1), "#4a8a4a")
ax.text(3.95, 1.4, "alerts", ha="center", fontsize=8.5, color="#4a8a4a")

c = "#b33"
ax.plot([2.0, 2.0, 13.15, 13.15], [0.5, 0.0, 0.0, 3.5], color=c, lw=1.6, ls="--")
arrow((13.15, 3.5), (12.65, 3.5), c, "--")
label(7.0, 0.0, "override / emergency stop", c)
plt.savefig("docs/architecture_diagram.png", dpi=170, bbox_inches="tight", facecolor="white")
