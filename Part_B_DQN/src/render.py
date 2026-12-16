"""Part B: watch the trained agent. Saves a landing as a GIF (works on a server, no window needed).

Usage:
    python src/render.py --model models/dqn.pt --seed 10000 --out plots/landing.gif
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from agent import DQNAgent
from env import make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/dqn.pt")
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--out", default="plots/landing.gif")
    p.add_argument("--max-steps", type=int, default=600)
    args = p.parse_args()

    from PIL import Image

    env = make_env(render_mode="rgb_array")
    agent = DQNAgent.load(args.model)
    state, _ = env.reset(seed=args.seed)
    frames, total, done, steps = [], 0.0, False, 0
    while not done and steps < args.max_steps:
        state, reward, terminated, truncated, _ = env.step(agent.act(state, epsilon=0.0))
        total += reward
        done = terminated or truncated
        steps += 1
        if steps % 2 == 0:
            frames.append(Image.fromarray(env.render()))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=40, loop=0)
    print(f"{steps} steps, total reward {total:.1f}, saved {args.out}")


if __name__ == "__main__":
    main()
