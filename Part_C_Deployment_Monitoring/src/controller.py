"""Part C: drone controller.

Wraps the trained policy network with the safety layer a real deployment needs:
  * every decision is logged (action, who chose it, state) for post-hoc analysis
  * a safety envelope cuts the engines if the drone leaves safe limits
  * a human can override the policy or trigger an emergency stop at any time

Priority of decisions: emergency stop > human override > policy.
"""
import json
import os
import time

import numpy as np

NOOP = 0  # engines off


def load_policy(path: str = "models/dqn.pt"):
    """Return `policy(state) -> action`.

    Uses Part B's agent if both the model file and `agent.DQNAgent` exist.
    Otherwise falls back to a random policy so Part C can be developed and
    tested before the model is ready. TODO: when B's agent.py is merged,
    check the class/loader names below match.
    """
    if os.path.exists(path):
        try:
            from agent import DQNAgent  # Part B
            agent = DQNAgent.load(path)
            return lambda state: agent.act(state, epsilon=0.0)
        except (ImportError, AttributeError) as e:
            print(f"[controller] could not load Part B agent ({e}); using random policy")
    else:
        print(f"[controller] {path} not found; using random policy")
    rng = np.random.default_rng(0)
    return lambda state: int(rng.integers(0, 4))


class SafetyEnvelope:
    """Limits beyond which the controller stops trusting the policy.

    LunarLander state: x, y, vx, vy, angle, angular velocity, leg1, leg2.
    """

    def __init__(self, max_abs_x=1.2, max_abs_angle=1.0, max_descent_speed=1.5):
        self.max_abs_x = max_abs_x
        self.max_abs_angle = max_abs_angle
        self.max_descent_speed = max_descent_speed

    def violation(self, state):
        x, y, vx, vy, angle = state[0], state[1], state[2], state[3], state[4]
        if abs(x) > self.max_abs_x:
            return "left safe landing zone"
        if abs(angle) > self.max_abs_angle:
            return "tilt too large"
        if vy < -self.max_descent_speed:
            return "descending too fast"
        return None


class DroneController:
    def __init__(self, policy, log_path="logs/actions.jsonl", envelope=None):
        self.policy = policy
        self.envelope = envelope or SafetyEnvelope()
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self._log = open(log_path, "a")
        self.estopped = False
        self.estop_reason = None
        self._override = None  # callable(state) -> action, set by a human operator
        self.step_count = 0

    # --- human controls -------------------------------------------------
    def emergency_stop(self, reason="operator pressed stop"):
        """Cut all engines. Stays stopped until reset() is called by a human."""
        self.estopped = True
        self.estop_reason = reason

    def set_override(self, fn):
        """Human takes control: fn(state) -> action. Pass None to hand back."""
        self._override = fn

    def reset(self):
        """Operator clears the stop and starts a new landing."""
        self.estopped = False
        self.estop_reason = None
        self._override = None
        self.step_count = 0

    # --- decision -------------------------------------------------------
    def act(self, state):
        source = "policy"
        if not self.estopped:
            problem = self.envelope.violation(state)
            if problem:
                self.emergency_stop(f"safety envelope: {problem}")

        if self.estopped:
            action, source = NOOP, "emergency_stop"
        elif self._override is not None:
            action, source = int(self._override(state)), "human"
        else:
            action = int(self.policy(state))

        self._write(state, action, source)
        self.step_count += 1
        return action

    def _write(self, state, action, source):
        record = {
            "t": time.time(),
            "step": self.step_count,
            "state": [round(float(s), 4) for s in state],
            "action": action,
            "source": source,
        }
        if source == "emergency_stop":
            record["reason"] = self.estop_reason
        self._log.write(json.dumps(record) + "\n")
        self._log.flush()

    def close(self):
        self._log.close()


if __name__ == "__main__":
    # Demo: one landing through the controller, with a log file.
    import gymnasium as gym

    env = gym.make("LunarLander-v2")
    ctrl = DroneController(load_policy())
    state, _ = env.reset(seed=1)
    done = False
    while not done:
        state, r, term, trunc, _ = env.step(ctrl.act(state))
        done = term or trunc
    ctrl.close()
    print(f"Landing finished after {ctrl.step_count} steps. Log: {ctrl.log_path}")
    if ctrl.estopped:
        print("Emergency stop:", ctrl.estop_reason)
