# Part C: Deployment, Monitoring and Ethics

*Covers brief sections 7 (system design), 8 (monitoring and maintenance) and 9 (ethics and risk). Code: `src/evaluate.py`, `src/controller.py`, `src/monitor.py`.*

## 1. End-to-end system design

![Architecture diagram](architecture_diagram.png)

The model is one small part of the system. A landing is only as safe as the pipeline around the policy network.

| Question | Answer |
| --- | --- |
| Where does training happen? | On a training server (cloud or lab machine) against the LunarLander simulator, which acts as a digital twin of the warehouse landing pad. |
| Where does inference run? | On the drone itself (edge). The policy is a small network, so one decision takes milliseconds on an onboard computer. |
| How is a model deployed? | Training produces `dqn.pt`. `evaluate.py` runs it on 100 fixed-seed test landings. Only a model that passes the success threshold is stored in the model registry and pushed to the drones. The previous version is kept for rollback. |
| How often is it updated? | Not on a fixed timer. A new model is deployed only when monitoring triggers retraining (section 2) or the warehouse changes, for example new pad hardware or a heavier payload. |

### Cloud or edge inference

| | Edge (on the drone) | Cloud |
| --- | --- | --- |
| Latency | Milliseconds, no network in the loop | Network delay on every control step |
| Connection loss | Drone keeps landing | Drone has no decisions |
| Safety | Self-contained, can always cut its own engines | Safety depends on the link |
| Updating | Needs a model push | Instant for all drones |

**Decision: edge inference.** A landing runs about 100 to 400 control steps and cannot wait for a network reply. The cloud is used only for training, model storage and collecting logs.

### Offline training or online adaptation

We train offline and deploy frozen weights. Learning online on a real drone would mean it explores, which means deliberately trying risky actions near people and equipment. Offline training lets us test every new model in simulation and against the evaluation gate before it flies. The cost is that the model cannot adapt by itself to a changed environment, which is why monitoring and retraining (section 2) matter.

## 2. Monitoring and maintenance

### Operational metrics

Computed per episode by `evaluate.py` and per window of 100 landings by `monitor.py`.

| Metric | Meaning | Why it matters |
| --- | --- | --- |
| Landing success rate | Share of landings that end at rest on both legs | Main health indicator |
| Crash frequency | Share of landings that end in a crash | Direct cost: damage and downtime |
| Average fuel use | Engine firing: 0.3 per main-engine step, 0.03 per side-engine step | Energy and battery use |
| Episode duration | Steps from start to touchdown | Detects hovering and wasted energy |

### Drift detection

`monitor.py` compares the latest 100 landings with the baseline measured when the model was approved.

| Signal | Threshold | Status raised |
| --- | --- | --- |
| Success rate | Below 75%, or 10 points below baseline | RETRAIN |
| Average fuel | More than 20% above baseline | WARNING |
| Average duration | More than 1.5 times baseline (possible hovering or fidgeting) | WARNING |
| Failed landings in a row | 3 or more | HALT_AND_CALL_HUMAN |

These thresholds are starting values. We set them after seeing the trained model's real baseline, and we state the final numbers in the results.

### When is retraining triggered?

When the status is RETRAIN. A human reviews the logs first to confirm the cause is a real change (new pad, new payload, worn motors) and not a one-off. The new model is trained, must beat the old one on the evaluation set, and is then deployed. If it does not, the old model stays and the cause is investigated.

### After repeated failures

Three failed landings in a row ground the drone (HALT). It does not retry on its own. A human inspects the drone and the action log and decides whether the cause is the model, the hardware or the environment. Only the operator can clear the stop (`controller.reset()`).

### Human override

Yes. The controller always gives priority in this order: emergency stop, then human override, then the policy. An operator can take control of any landing or cut all engines at any moment, and the log records which source chose each action.

## 3. Ethics and risk analysis

### Safety

- **Human workers nearby.** Landing happens in a defined zone, and the drone should not fly over people. The safety envelope in `controller.py` watches position, tilt and descent speed, and triggers an emergency stop if any limit is passed.
- **Emergency shutdown.** An operator can cut all engines at any time, and the envelope can do the same automatically. Cutting engines is not always the safest option near the ground, so a real system would add a controlled-descent mode and a physical kill switch independent of the software.

### Reward hacking

The agent optimises the reward, not our intention. Two realistic failures:

| Failure | Why the reward allows it | Mitigation |
| --- | --- | --- |
| **Hovering or never finishing.** The agent avoids the crash penalty by not completing the landing. | Crashing costs -100, and staying on or above the pad costs only the fuel burned per step. | Small penalty per time step, an episode time limit (timeouts count as failures in `evaluate.py`), and duration as a monitored metric. |
| **Leg-contact farming.** The agent touches down and lifts off to collect the +10 leg-contact reward again. | Contact reward is paid per touch. | Check the final outcome (rest on both legs), not only the total reward. |

Part A's reward wrapper adds the time penalty. In our tests the trained model sometimes reaches the ground but does not come to rest, which timed out in 12% of test landings. Our evaluation judges success by landing outcome rather than reward alone, so these runs count as failures. Reward alone is not trusted as proof of a good landing: always watch landings, not just curves.

### Transparency

- **Action logging.** `controller.py` writes every step to `logs/actions.jsonl`: time, state, action and whether the policy, a human or the emergency stop chose it.
- **Post-hoc analysis.** After a failure we can replay the log, see the state at each decision, see when the envelope or a human intervened, and tell whether the model, the sensors or the environment was at fault.

### Responsibility

A named human operator is responsible for each deployment: they approve each model version, respond to HALT alerts, and decide on retraining. The team (developers) is responsible for the evaluation gate and for the documented limits of the model: it was trained only in simulation, with no wind or sensor noise beyond the simulator's, and it has never flown a real drone. A model that passed the simulator test is a candidate for supervised real-world trials, not a certified system.

## 4. Limitations

- LunarLander is a 2D simulation. A real drone needs 3D control, sensor noise, wind and battery models.
- DQN uses four discrete thruster commands. Real motors are continuous, so a real system would use a continuous-control method such as SAC or DDPG.
- Drift thresholds are not validated against real flight data.
