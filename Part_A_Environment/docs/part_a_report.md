# Part A: Problem Formulation, Business Interpretation and Reward Design

*Covers brief sections 1, 4, 5 and the reward-hacking evidence for section 9. Code: `src/env.py`, `src/baseline.py`.*

## 1. Scenario

A warehouse uses autonomous drones for inventory inspection, parcel delivery and internal transport. Every flight ends with a landing on a charging pad. A bad landing damages equipment, causes downtime and endangers workers nearby. We train a reinforcement learning agent in the LunarLander simulator, which acts as a digital twin of this landing task, to land safely while using as little fuel as possible.

## 2. Reinforcement learning formulation

| Element | Definition in this project |
| --- | --- |
| **Agent** | The autonomous drone controller. |
| **Environment** | The `LunarLander-v2` simulator (Gymnasium 0.29.1). |
| **State** | 8 numbers: horizontal position, height, horizontal speed, vertical speed, tilt angle, rotation speed, and whether the left and right landing legs touch the ground. |
| **Actions** | 4 discrete thruster commands: engines off, left side engine, main engine, right side engine. |
| **Reward** | The simulator rewards moving toward the pad, slowing down and staying upright. Landing gives +100, a crash gives -100, each leg touching the ground gives +10, firing the main engine costs 0.3 per step and a side engine 0.03 per step. Fuel is therefore part of the reward. |
| **Episode** | One descent attempt. It ends when the drone rests on the ground, crashes, leaves the screen or reaches 1000 steps. |

### Mapping to the real system

| RL concept | LunarLander | Real system |
| --- | --- | --- |
| Agent | Lander | Drone |
| State | Position, velocity, angle, leg contact | Drone pose and speed from onboard sensors |
| Action | Thrusters | Motor commands |
| Reward | Safe landing, low fuel | Successful docking at low energy cost |
| Episode | One descent | One landing |

## 3. Business interpretation

- **What the lander represents.** A delivery or inspection drone returning to a charging pad.
- **What fuel corresponds to.** Battery energy. Firing the main engine is the expensive action, like running motors at full power. Less fuel per landing means more flights per charge and less time on the charger.
- **Consequences of a crash.** Damaged drone, parcel and pad; downtime while the drone is repaired or replaced; and a safety risk for any worker nearby. A crash costs far more than the energy saved, which is why the reward punishes it hard.
- **Where it would be deployed.** Warehouse drones, robotic docking stations, autonomous vehicle parking and spacecraft guidance all share the same problem: reach a precise spot slowly and efficiently.

## 4. Baseline

A random agent, run by `baseline.py` on 100 test landings, shows what no learning looks like.

| Metric | Random agent |
| --- | --- |
| Success rate | 0% |
| Crash rate | 100% |
| Average fuel | 8.3 |
| Average duration | 92 steps |
| Average reward | -182.2 |

## 5. Reward engineering: the hovering problem

The simulator's reward never punishes time. A crash costs 100 points, while floating in the air costs only the fuel burned. An agent can therefore learn to **delay or avoid finishing the landing**, for example by hovering. This is reward hacking: it can score acceptably without doing what we want.

`env.py` adds a `HoverPenalty` wrapper that subtracts 0.1 per step, so a quick landing always beats floating. We trained the same DQN (Part B) twice, once with the plain reward and once with the wrapper, and evaluated both on the same 100 test landings in the plain environment.

| Metric | Plain reward | With hover penalty |
| --- | --- | --- |
| Success rate | 53% | **84%** |
| Crash rate | 7% | **0%** |
| Timeouts (landed but never at rest after 1000 steps) | 20% | 12% |
| Average fuel | 58.0 | **43.4** |
| Average duration (steps) | 524 | **367** |
| Training episodes to reach average reward 230 | 337 | 470 |

We checked what the timeouts look like. In all 20 timeouts of the plain model and all 12 of the penalised model, the lander ends the run on the ground (height 0), mostly on both legs, but the simulator never ends the episode because the lander does not come to rest. This is not hovering in the air, but it is the same kind of failure: the landing is never completed. In the one penalised-model timeout whose actions we inspected, the lander touched down at step 233, then spent the remaining steps idling or pulsing a side engine. Across all 12 penalised-model timeouts the average fuel was 56.7, against 41.4 for a successful landing.

The penalty cut these timeouts from 20% to 12% and raised the success rate by 31 points, at the cost of a longer training run. It reduces the problem but does not remove it, so duration and fuel stay monitored metrics (Part C).

Each run used a single training seed, so these numbers show a clear direction, not a precise effect size.

## 6. Limitations

- LunarLander is 2D, with no wind in this configuration and perfect sensors. A real drone needs 3D control, sensor noise and battery models.
- The 0.1 penalty was chosen by us and tried once. A systematic search over penalty values would be the next step.
