"""Part C: evaluation of a landing policy.

Runs N test episodes with no exploration and writes one row per episode to
logs/eval.csv. Metrics follow the project brief: landing success, crashes,
fuel use and episode duration.

Usage:
    python src/evaluate.py --episodes 100                 # trained model
    python src/evaluate.py --episodes 100 --policy random # baseline
"""
import argparse
import csv
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

# Fuel model agreed by the team (see project doc):
MAIN_ENGINE_FUEL = 0.3   # per step with action 2
SIDE_ENGINE_FUEL = 0.03  # per step with action 1 or 3

FIELDS = ["episode", "seed", "reward", "steps", "fuel", "success", "crash", "timeout", "pad_ok"]


def fuel_for_action(action: int) -> float:
    if action == 2:
        return MAIN_ENGINE_FUEL
    if action in (1, 3):
        return SIDE_ENGINE_FUEL
    return 0.0


def make_env(shaped: bool = False):
    """Use Part A's environment if it exists, else plain LunarLander-v2."""
    try:
        from env import make_env as team_make_env
        return team_make_env(shaped=shaped)
    except ImportError:
        return gym.make("LunarLander-v2")


def random_policy(env):
    return lambda state: env.action_space.sample()


def run_episode(env, policy, seed: int, max_steps: int = 1000) -> dict:
    """One landing attempt. `policy(state) -> action in {0,1,2,3}`."""
    state, _ = env.reset(seed=seed)
    total, fuel, steps = 0.0, 0.0, 0
    terminated = truncated = False
    last_reward = 0.0
    while not (terminated or truncated) and steps < max_steps:
        action = int(policy(state))
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        last_reward = reward
        fuel += fuel_for_action(action)
        steps += 1
    legs_down = state[6] > 0.5 and state[7] > 0.5
    # LunarLander gives +100 when the lander comes to rest, -100 when it crashes.
    success = bool(terminated and legs_down and last_reward > 50)
    crash = bool(terminated and last_reward < -50)
    return {
        "reward": round(total, 2),
        "steps": steps,
        "fuel": round(fuel, 2),
        "success": int(success),
        "crash": int(crash),
        "timeout": int(not terminated),
        "pad_ok": int(success and abs(state[0]) <= 0.2),  # stopped on the pad
    }


def evaluate(policy, env, episodes: int = 100, seed0: int = 10_000, out_csv: str = "logs/eval.csv"):
    """Evaluate on fixed seeds so runs are comparable between models."""
    rows = []
    for i in range(episodes):
        row = run_episode(env, policy, seed=seed0 + i)
        rows.append({"episode": i, "seed": seed0 + i, **row})
    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    return rows


def summarize(rows) -> dict:
    n = len(rows)
    return {
        "episodes": n,
        "success_rate": sum(r["success"] for r in rows) / n,
        "crash_rate": sum(r["crash"] for r in rows) / n,
        "timeout_rate": sum(r["timeout"] for r in rows) / n,
        "pad_rate": sum(r["pad_ok"] for r in rows) / n,
        "avg_reward": float(np.mean([r["reward"] for r in rows])),
        "avg_fuel": float(np.mean([r["fuel"] for r in rows])),
        "avg_steps": float(np.mean([r["steps"] for r in rows])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--model", default="models/dqn.pt")
    p.add_argument("--policy", choices=["dqn", "random"], default="dqn")
    p.add_argument("--out", default="logs/eval.csv")
    args = p.parse_args()

    env = make_env()
    if args.policy == "random":
        policy = random_policy(env)
    else:
        from controller import load_policy
        policy = load_policy(args.model)
    rows = evaluate(policy, env, args.episodes, out_csv=args.out)
    s = summarize(rows)
    print(f"Evaluated {s['episodes']} episodes ({args.policy})")
    print(f"  success rate : {s['success_rate']:.0%}   (on the pad: {s['pad_rate']:.0%})")
    print(f"  crash rate   : {s['crash_rate']:.0%}   timeouts: {s['timeout_rate']:.0%}")
    print(f"  avg fuel     : {s['avg_fuel']:.1f}")
    print(f"  avg duration : {s['avg_steps']:.0f} steps")
    print(f"  avg reward   : {s['avg_reward']:.1f}")


if __name__ == "__main__":
    main()
