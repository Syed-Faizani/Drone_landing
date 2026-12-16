"""Part B: train the DQN agent.

Usage:
    python src/train.py                       # plain reward
    python src/train.py --shaped --tag shaped # with Part A's hover penalty

Writes models/dqn<tag>.pt (best model so far) and logs/training<tag>.csv with
columns: episode, reward, steps, epsilon.
"""
import argparse
import csv
import os
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

from agent import DQNAgent
from env import make_env

# Exploration schedule: start fully random, decay slowly, never below 1%.
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.01, 0.99   # decay applied once per episode
LEARN_EVERY = 4                                    # environment steps between learning steps
SOLVED_AT = 230                                    # stop early when the 100-episode average reaches this


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--shaped", action="store_true", help="use the hover-penalty reward wrapper")
    p.add_argument("--tag", default="", help="suffix for output files, e.g. 'shaped'")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.set_num_threads(1)
    tag = f"_{args.tag}" if args.tag else ""
    model_path, log_path = f"models/dqn{tag}.pt", f"logs/training{tag}.csv"
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    env = make_env(shaped=args.shaped)
    agent = DQNAgent(seed=args.seed)
    epsilon, window, best_avg, total_steps = EPS_START, deque(maxlen=100), -np.inf, 0

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "steps", "epsilon"])
        for ep in range(1, args.episodes + 1):
            state, _ = env.reset(seed=args.seed * 100_000 + ep)
            ep_reward, steps, done = 0.0, 0, False
            while not done:
                action = agent.act(state, epsilon)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                # `terminated` (not `truncated`) tells the agent the future value is zero.
                agent.remember(state, action, reward, next_state, terminated)
                total_steps += 1
                if total_steps % LEARN_EVERY == 0:
                    agent.learn()
                state, ep_reward, steps = next_state, ep_reward + reward, steps + 1
            epsilon = max(EPS_END, epsilon * EPS_DECAY)
            window.append(ep_reward)
            avg = float(np.mean(window))
            writer.writerow([ep, round(ep_reward, 2), steps, round(epsilon, 4)])
            f.flush()

            if len(window) == 100 and avg > best_avg:
                best_avg = avg
                agent.save(model_path)
            if ep % 25 == 0:
                print(f"episode {ep:4d}  reward {ep_reward:8.1f}  avg100 {avg:8.1f}  epsilon {epsilon:.3f}", flush=True)
            if len(window) == 100 and avg >= SOLVED_AT:
                print(f"Reached average {avg:.1f} at episode {ep}. Stopping early.")
                break

    if not os.path.exists(model_path):
        agent.save(model_path)  # run was shorter than 100 episodes
    print(f"Best 100-episode average: {best_avg:.1f}. Model saved to {model_path}")


if __name__ == "__main__":
    main()
