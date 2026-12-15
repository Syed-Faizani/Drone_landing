"""Part C: operational monitoring and drift detection.

Reads the per-episode results written by evaluate.py (or by a live fleet, same
columns) and answers: is the policy still healthy, and what should happen next?

Usage:
    python src/monitor.py --baseline logs/eval.csv --recent logs/recent.csv
"""
import argparse
import csv

# Thresholds. Tune them and justify the values in the report.
MIN_SUCCESS_RATE = 0.75        # below this: retrain (baseline model scores 84%)
MAX_SUCCESS_DROP = 0.10        # vs. baseline: absolute drop that signals drift
MAX_FUEL_INCREASE = 0.20       # vs. baseline: +20% fuel signals drift
MAX_CONSECUTIVE_FAILURES = 3   # stop and call a human
WINDOW = 100                   # landings per monitoring window

OK, WARNING, RETRAIN, HALT = "OK", "WARNING", "RETRAIN", "HALT_AND_CALL_HUMAN"


def load(path):
    with open(path) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def metrics(rows):
    n = len(rows)
    return {
        "n": n,
        "success_rate": sum(r["success"] for r in rows) / n,
        "crash_rate": sum(r["crash"] for r in rows) / n,
        "avg_fuel": sum(r["fuel"] for r in rows) / n,
        "avg_steps": sum(r["steps"] for r in rows) / n,
    }


def consecutive_failures(rows):
    count = 0
    for r in reversed(rows):
        if r["success"]:
            break
        count += 1
    return count


def check(baseline_rows, recent_rows):
    """Return (status, list of reasons). Status severity: OK < WARNING < RETRAIN < HALT."""
    base, cur = metrics(baseline_rows), metrics(recent_rows[-WINDOW:])
    reasons, status = [], OK

    def raise_to(level):
        nonlocal status
        order = [OK, WARNING, RETRAIN, HALT]
        if order.index(level) > order.index(status):
            status = level

    fails = consecutive_failures(recent_rows)
    if fails >= MAX_CONSECUTIVE_FAILURES:
        raise_to(HALT)
        reasons.append(f"{fails} failed landings in a row")
    if cur["success_rate"] < MIN_SUCCESS_RATE:
        raise_to(RETRAIN)
        reasons.append(f"success rate {cur['success_rate']:.0%} is below {MIN_SUCCESS_RATE:.0%}")
    if base["success_rate"] - cur["success_rate"] > MAX_SUCCESS_DROP:
        raise_to(RETRAIN)
        reasons.append(f"success rate fell {base['success_rate'] - cur['success_rate']:.0%} vs. baseline")
    if base["avg_fuel"] > 0 and cur["avg_fuel"] > base["avg_fuel"] * (1 + MAX_FUEL_INCREASE):
        raise_to(WARNING)
        reasons.append(f"fuel use {cur['avg_fuel']:.1f} vs. baseline {base['avg_fuel']:.1f}")
    if cur["avg_steps"] > base["avg_steps"] * 1.5:
        raise_to(WARNING)
        reasons.append(f"landings take {cur['avg_steps']:.0f} steps vs. {base['avg_steps']:.0f} (hovering or fidgeting?)")
    return status, reasons, base, cur


ACTIONS = {
    OK: "No action.",
    WARNING: "Log it and review the flagged metric at the next maintenance check.",
    RETRAIN: "Schedule retraining on the training server, then re-run evaluate.py before deploying.",
    HALT: "Ground the drone, notify the human operator, inspect the action log.",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default="logs/eval.csv")
    p.add_argument("--recent", default="logs/recent.csv")
    args = p.parse_args()
    status, reasons, base, cur = check(load(args.baseline), load(args.recent))
    print(f"Status: {status}")
    for r in reasons:
        print(f"  - {r}")
    print(f"Baseline: success {base['success_rate']:.0%}, fuel {base['avg_fuel']:.1f}, steps {base['avg_steps']:.0f}")
    print(f"Recent  : success {cur['success_rate']:.0%}, fuel {cur['avg_fuel']:.1f}, steps {cur['avg_steps']:.0f}")
    print("Next step:", ACTIONS[status])


if __name__ == "__main__":
    main()
