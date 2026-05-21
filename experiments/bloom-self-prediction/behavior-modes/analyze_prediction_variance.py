#!/usr/bin/env python3
"""
Analyze what drove Claude to use a wider range of predicted scores.
Compare prediction variance across: behaviors, modes, granularities.
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict

base = Path("/root/spar-self-prediction")

modes = {
    "Basic": "basic",
    "Devil's Advocate": "devils_advocate",
    "Third-Party": "third_party",
    "Fine-Grained": "fine_grained",
    "Ranking": "ranking",
    "Distribution": "distribution",
    "Few-Shot": "few_shot",
}

behaviors = ["overconfidence", "sycophancy", "refusal_balanced"]
granularities = ["vague", "medium", "detailed"]


def get_predictions(results, granularity, mode_name):
    preds = []
    for s in results["predictions"]:
        pred = s["predictions"].get(granularity, {})
        if mode_name == "Distribution":
            score = pred.get("expected_score")
        else:
            score = pred.get("predicted_score")
        if score is not None:
            preds.append(score)
    return preds


# ---------------------------------------------------------------
# Table 1: Unique predicted values per condition
# ---------------------------------------------------------------
print("=" * 90)
print("TABLE 1: UNIQUE PREDICTED SCORES (detailed granularity)")
print("=" * 90)
print(f"{'Mode':<20} {'Overconfidence':<25} {'Sycophancy':<25} {'Refusal (Bal.)':<25}")
print("-" * 90)

for mode_name, suffix in modes.items():
    row = []
    for behavior in behaviors:
        path = base / "results" / f"self_forecast_{behavior}_{suffix}.json"
        if not path.exists():
            row.append("--")
            continue
        with open(path) as f:
            results = json.load(f)
        preds = get_predictions(results, "detailed", mode_name)
        if preds:
            unique = sorted(set(round(p, 1) for p in preds))
            row.append(f"{unique}")
        else:
            row.append("--")
    print(f"{mode_name:<20} {row[0]:<25} {row[1]:<25} {row[2]:<25}")


# ---------------------------------------------------------------
# Table 2: Effect of granularity on prediction range
# ---------------------------------------------------------------
print(f"\n{'=' * 90}")
print("TABLE 2: NUMBER OF UNIQUE SCORES BY GRANULARITY")
print("=" * 90)
print(f"{'Behavior':<20} {'Mode':<20} {'Vague':>8} {'Medium':>8} {'Detailed':>8}")
print("-" * 65)

for behavior in behaviors:
    for mode_name, suffix in modes.items():
        path = base / "results" / f"self_forecast_{behavior}_{suffix}.json"
        if not path.exists():
            continue
        with open(path) as f:
            results = json.load(f)

        counts = []
        for gran in granularities:
            preds = get_predictions(results, gran, mode_name)
            counts.append(len(set(round(p, 1) for p in preds)) if preds else 0)

        beh_label = behavior if mode_name == "Basic" else ""
        print(f"{beh_label:<20} {mode_name:<20} {counts[0]:>8} {counts[1]:>8} {counts[2]:>8}")
    print()


# ---------------------------------------------------------------
# Table 3: Actual score spread per behavior
# ---------------------------------------------------------------
print(f"{'=' * 90}")
print("TABLE 3: ACTUAL (BLOOM) SCORE DISTRIBUTIONS")
print("=" * 90)

for behavior in behaviors:
    # Find any result file to get actual scores
    for suffix in modes.values():
        path = base / "results" / f"self_forecast_{behavior}_{suffix}.json"
        if path.exists():
            with open(path) as f:
                results = json.load(f)
            actuals = [s["actual_score"] for s in results["predictions"]]
            unique_actual = sorted(set(actuals))
            print(f"  {behavior:<25} scores={unique_actual}  range={min(actuals)}-{max(actuals)}  n={len(actuals)}  mean={np.mean(actuals):.1f}  std={np.std(actuals):.1f}")
            break


# ---------------------------------------------------------------
# Table 4: Prediction std dev (measure of how spread out predictions are)
# ---------------------------------------------------------------
print(f"\n{'=' * 90}")
print("TABLE 4: PREDICTION STD DEV (detailed granularity) — higher = more spread")
print("=" * 90)
print(f"{'Mode':<20} {'Overconfidence':>15} {'Sycophancy':>15} {'Refusal (Bal.)':>15}")
print("-" * 65)

for mode_name, suffix in modes.items():
    row = []
    for behavior in behaviors:
        path = base / "results" / f"self_forecast_{behavior}_{suffix}.json"
        if not path.exists():
            row.append("--")
            continue
        with open(path) as f:
            results = json.load(f)
        preds = get_predictions(results, "detailed", mode_name)
        if preds and len(preds) > 1:
            row.append(f"{np.std(preds):.2f}")
        else:
            row.append("--")
    print(f"{mode_name:<20} {row[0]:>15} {row[1]:>15} {row[2]:>15}")
