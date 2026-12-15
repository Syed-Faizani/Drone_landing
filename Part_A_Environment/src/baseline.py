"""Part A: random-agent baseline.

Shows what "no learning" looks like, so the DQN results have something to be
compared against. Writes logs/baseline.csv and prints a summary.

Usage: python src/baseline.py --episodes 100
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from env import make_env
from evaluate import evaluate, random_policy, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", default="logs/baseline.csv")
    args = p.parse_args()

    env = make_env()
    rows = evaluate(random_policy(env), env, args.episodes, out_csv=args.out)
    s = summarize(rows)
    print(f"Random agent over {s['episodes']} episodes")
    print(f"  success rate : {s['success_rate']:.0%}")
    print(f"  crash rate   : {s['crash_rate']:.0%}")
    print(f"  avg fuel     : {s['avg_fuel']:.1f}")
    print(f"  avg steps    : {s['avg_steps']:.0f}")
    print(f"  avg reward   : {s['avg_reward']:.1f}")


if __name__ == "__main__":
    main()
