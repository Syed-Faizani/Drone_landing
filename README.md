# Autonomous Drone Landing with Deep Q-Learning

A DQN agent that learns to land safely and efficiently in the `LunarLander-v2` simulator, treated as a digital twin of a warehouse drone landing on a charging pad. The project covers the full system: training, evaluation, a safety-aware controller, monitoring, and an ethics analysis.

## Team and ownership

| Member | Part | Code | Report |
| --- | --- | --- | --- |
| Member A | Problem formulation, environment, reward design | `src/env.py`, `src/baseline.py` | `docs/part_a_report.md` |
| Member B | DQN agent, training, learning curve | `src/agent.py`, `src/train.py`, `src/plot.py`, `src/render.py` | `docs/part_b_report.md` |
| Member C | Evaluation, deployment, monitoring, ethics | `src/evaluate.py`, `src/controller.py`, `src/monitor.py`, `docs/make_diagram.py` | `docs/part_c_report.md` |

## Results

Evaluated on 100 fixed test landings, always in the plain environment:

| | Random agent | DQN, plain reward | DQN, hover penalty (deployed) |
| --- | --- | --- | --- |
| Success rate | 0% | 53% | **84%** |
| Crash rate | 100% | 7% | **0%** |
| Average fuel | 8.3 | 58.0 | **43.4** |

![Learning curve](plots/learning_curve.png)

![Architecture](docs/architecture_diagram.png)

## Setup

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If installing Box2D fails, install `swig` first (`pip install swig`), or on Windows install the Microsoft C++ Build Tools. The project requires Gymnasium 0.29.1 because newer versions replaced `LunarLander-v2` with `v3`.

## Run

```bash
python src/baseline.py --episodes 100                  # A: random baseline
python src/train.py --shaped --tag shaped              # B: train with hover penalty (a few minutes on a laptop CPU)
python src/train.py                                    # B: train with plain reward, for comparison
python src/plot.py --logs logs/training_plain.csv logs/training_shaped.csv --labels "Plain reward" "With hover penalty"
python src/evaluate.py --episodes 100                  # C: evaluate models/dqn.pt
python src/controller.py                               # C: one landing through the safety controller
python src/monitor.py --baseline logs/eval.csv --recent logs/eval.csv   # C: drift check
python src/render.py --seed 10001 --out plots/landing.gif               # B: watch a landing
```

Note: `models/dqn.pt` is the deployed model (trained with the hover penalty). `models/dqn_plain.pt` is the comparison model. Training is random, so a new run will give slightly different numbers than those above.

## Layout

```
src/       code (see ownership table)
docs/      reports for each part, architecture diagram
models/    trained models
logs/      training curves and evaluation results (CSV)
plots/     learning curve and example landing
```
