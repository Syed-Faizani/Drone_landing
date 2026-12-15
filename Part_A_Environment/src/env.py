"""Part A: environment and problem design.

`make_env()` is the single place where the LunarLander simulator is created.
Everyone (training, evaluation, controller) calls it, so the whole team uses
exactly the same environment.

RL formulation (see docs/part_a_report.md):
  Agent       autonomous drone controller
  Environment LunarLander-v2 simulator (digital twin of a warehouse landing pad)
  State       8 numbers: x, y, vx, vy, angle, angular velocity, left leg contact, right leg contact
  Actions     0 = engines off, 1 = fire left side engine, 2 = fire main engine, 3 = fire right side engine
  Reward      shaped by the simulator: approach pad, slow down, stay upright, +100 landed, -100 crashed,
              -0.3 per main-engine step, -0.03 per side-engine step (fuel)
  Episode     one descent attempt, ends on landing, crash, leaving the screen or 1000 steps
"""
import gymnasium as gym

ACTION_NAMES = ["engines off", "left engine", "main engine", "right engine"]
STATE_NAMES = ["x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg", "right_leg"]


class HoverPenalty(gym.Wrapper):
    """Reward-engineering wrapper against hovering.

    The plain simulator never punishes time, so an agent can learn to stay in
    the air to avoid the -100 crash penalty. This adds a small cost per step so
    that a quick, clean landing always beats floating around.
    """

    def __init__(self, env, step_penalty: float = 0.1):
        super().__init__(env)
        self.step_penalty = step_penalty

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        return state, reward - self.step_penalty, terminated, truncated, info


def make_env(shaped: bool = False, render_mode=None):
    """Create the lander. `shaped=True` adds the HoverPenalty wrapper.

    Evaluation always uses shaped=False so results are comparable.
    """
    env = gym.make("LunarLander-v2", render_mode=render_mode)
    if shaped:
        env = HoverPenalty(env)
    return env
