# Team workflow: how each member contributes on GitHub

Each member adds **only their own files** from their own account, on their own branch, so the commit history shows who built which part.

## 1. One person creates the repository (once)

1. On GitHub: **New repository** → name `drone-landing` → tick "Add a README" → Create.
2. **Settings → Collaborators** → add the other two members.
3. Everyone runs `git clone <repo-url>` and `cd drone-landing`.
4. Everyone sets their own identity, matching their GitHub account email:
   ```bash
   git config user.name "Your Name"
   git config user.email "you@example.com"
   ```
5. Unzip the project files into the cloned folder (replace the README if asked).

## 2. Each member commits their part

Work in small commits (one file or one idea each), several days apart if you can. Commit messages are suggestions; use your own words.

### Member A

```bash
git checkout -b feature/environment
git add src/env.py && git commit -m "Add environment factory and hover-penalty wrapper"
git add src/baseline.py && git commit -m "Add random-agent baseline"
git add docs/part_a_report.md && git commit -m "Write problem formulation, business case and reward analysis"
git push -u origin feature/environment
```

### Member B

```bash
git checkout -b feature/dqn
git add src/agent.py && git commit -m "Add Q-network, replay buffer and DQN agent"
git add src/train.py && git commit -m "Add training loop with epsilon-greedy schedule"
git add src/plot.py src/render.py && git commit -m "Add learning-curve plot and landing renderer"
git add models/ logs/training*.csv plots/ && git commit -m "Add trained models, training logs and learning curve"
git add docs/part_b_report.md && git commit -m "Write DQN implementation and results report"
git push -u origin feature/dqn
```

### Member C

```bash
git checkout -b feature/monitoring
git add src/evaluate.py && git commit -m "Add evaluation script with success, crash, fuel and duration metrics"
git add src/controller.py && git commit -m "Add controller with action log, emergency stop and human override"
git add src/monitor.py && git commit -m "Add drift detection and retraining triggers"
git add docs/make_diagram.py docs/architecture_diagram.png && git commit -m "Add system architecture diagram"
git add logs/eval*.csv && git commit -m "Add evaluation results"
git add docs/part_c_report.md && git commit -m "Write deployment, monitoring and ethics report"
git push -u origin feature/monitoring
```

### Shared files (any one member, after the three branches are merged)

`README.md`, `requirements.txt`, `.gitignore`, `TEAMWORK.md`.

## 3. Pull requests

1. Each member opens a pull request from their branch into `main`.
2. Review in a circle: **A reviews B, B reviews C, C reviews A.** Leave at least one real comment.
3. Merge with a normal merge commit (not squash), so individual commits stay visible.
4. After all three merge, one person runs the full test below on a fresh clone.

## 4. Final check on a fresh clone

```bash
git clone <repo-url> check && cd check
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/evaluate.py --episodes 100
```

You should see a success rate around 84%.

## 5. Before the presentation

The professor can ask any member about any part. Make sure each of you can answer:

- **A:** Why does the reward need a time penalty? What is the state, and what do the four actions do? What does fuel mean for a real drone?
- **B:** What do the replay buffer and the target network do, and what happens without them? Why does ε decay? Why did the learning curve rise?
- **C:** Why run inference on the drone and not in the cloud? What triggers retraining, and what happens after three failed landings? Who is responsible when it fails?

Each member should also run the code once on their own computer and read the other two reports.

**The 10-minute presentation:** A ≈ 3 min (use case, RL formulation), B ≈ 3.5 min (technical approach, results), C ≈ 3.5 min (deployment, monitoring, ethics).
