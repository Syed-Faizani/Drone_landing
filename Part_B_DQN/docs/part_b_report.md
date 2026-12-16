# Part B: DQN Implementation and Results

*Covers brief sections 6.1 and 6.2. Code: `src/agent.py`, `src/train.py`, `src/plot.py`.*

## 1. Algorithm: Deep Q-Network

DQN learns a function that estimates, for the current state, how good each of the four actions is. The agent picks the best-looking action, observes the reward, and improves its estimates from experience.

| Component | What it does in our code |
| --- | --- |
| **Q-network** | A small neural network (`QNetwork` in `agent.py`): 8 state inputs, two hidden layers of 128 units with ReLU, 4 outputs (one value per action). |
| **ε-greedy exploration** | With probability ε the agent takes a random action, otherwise the action with the highest estimated value. |
| **Experience replay** | Every step is stored in a memory of 100,000 transitions. Learning uses random batches of 64 from it, which breaks the correlation between consecutive steps and makes learning stable. |
| **Target network** | A slowly-updated copy of the Q-network provides the learning targets. It moves 0.5% toward the main network after every learning step, so targets do not chase themselves. |

### Settings

| Setting | Value | Why |
| --- | --- | --- |
| Network size | 8 → 128 → 128 → 4 | Brief asks for 1–2 hidden layers; this is enough for an 8-number state. |
| Learning rate | 0.0005 (Adam) | Common stable choice for this task. |
| Discount factor | 0.99 | Landing success is far in the future, so later rewards must count almost fully. |
| Exploration schedule | ε starts at 1.0, multiplied by 0.99 each episode, floor 0.01 | Random at first, mostly greedy after about 300 episodes. |
| Batch size | 64 | |
| Learning frequency | One learning step every 4 environment steps | Faster training with little loss in quality. |

We did not tune these values. They are the first reasonable settings, and they worked.

## 2. Results

![Learning curve](../plots/learning_curve.png)

The curve shows total reward per episode (faint line) and its 100-episode average (bold line). Both runs start near -250, the level of a random agent that crashes, rise steadily and pass the 200 mark that counts as solved. Training stops automatically when the 100-episode average reaches 230.

| | Plain reward | With hover penalty (deployed model) |
| --- | --- | --- |
| Episodes until average reward 230 | 337 | 470 |
| Test success rate (100 landings) | 53% | 84% |
| Test crash rate | 7% | 0% |
| Test average fuel | 58.0 | 43.4 |

For comparison, the random baseline lands 0% of the time and crashes in every attempt (Part A).

### Learned behaviour

The early part of the curve is the agent crashing almost every time; the rise afterwards is it learning to slow down and level out before touching the ground. The test results show two behaviours. In 84% of attempts the deployed model lands and comes to rest, in about 270 steps and with about 41 units of fuel, and it never crashed in our 100 test landings. In 12% of attempts it reaches the ground but does not come to rest, and the run ends at the 1000-step limit; in the case we inspected, it kept pulsing a side engine after touchdown. Those runs use about 57 units of fuel. The model trained without the penalty does this more often (20% of attempts).

> **Member B: watch the agent before presenting.** Run `python src/render.py --model models/dqn.pt` and describe in your own words what the lander does in a typical success and a typical timeout. This description is a required part of the results and is yours to write.

## 3. Limitations

- One training seed per run. Another seed could give a different learning curve.
- Settings were not tuned, and the agent was trained only for this one simulator.
- DQN needs discrete actions. A real drone has continuous motor commands, so SAC or DDPG would be the next step.
