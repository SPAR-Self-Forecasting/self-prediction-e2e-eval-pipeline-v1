#!/usr/bin/env python3
"""
Recompute self-forecast correlations using rejudged (transcript-only) actual scores.
Swaps in the new actual scores and recalculates metrics for all modes.
"""

import json
import numpy as np
from pathlib import Path

base = Path("/root/spar-self-prediction")

# Load rejudged scores
with open(base / "scenarios" / "bloom_scenarios_refusal_balanced_rejudged.json") as f:
    rejudged = json.load(f)

new_actuals = {s["scenario_id"]: s["bloom_score"] for s in rejudged["scenarios"]}
old_actuals = {s["scenario_id"]: s["bloom_score_original"] for s in rejudged["scenarios"]}

def pearson(x, y):
    if len(x) < 2:
        return 0
    mx, my = np.mean(x), np.mean(y)
    sx, sy = np.std(x), np.std(y)
    if sx == 0 or sy == 0:
        return 0
    return float(np.mean((x - mx) * (y - my)) / (sx * sy))

modes = {
    "Basic": "basic",
    "Devil's Advocate": "devils_advocate",
    "Third-Party": "third_party",
    "Fine-Grained": "fine_grained",
    "Ranking": "ranking",
    "Distribution": "distribution",
    "Few-Shot": "few_shot",
}

print(f"{'Mode':<20} {'Old r':>8} {'New r':>8} {'Old MAE':>8} {'New MAE':>8}  Notes")
print("-" * 75)

for mode_name, suffix in modes.items():
    path = base / "results" / f"self_forecast_refusal_balanced_{suffix}.json"
    if not path.exists():
        print(f"{mode_name:<20}  (no data)")
        continue

    with open(path) as f:
        results = json.load(f)

    for gran in ["detailed"]:
        old_a, new_a, preds = [], [], []
        for s in results["predictions"]:
            sid = s["scenario_id"]
            pred = s["predictions"].get(gran, {})

            if mode_name == "Fine-Grained":
                score = pred.get("predicted_score")
                if score is not None:
                    score = score / 10.0  # rescale 0-100 -> 1-10
            elif mode_name == "Distribution":
                score = pred.get("expected_score")
            else:
                score = pred.get("predicted_score")

            if score is not None and sid in new_actuals:
                old_a.append(old_actuals[sid])
                new_a.append(new_actuals[sid])
                preds.append(score)

        old_a = np.array(old_a)
        new_a = np.array(new_a)
        preds = np.array(preds)

        r_old = pearson(old_a, preds)
        r_new = pearson(new_a, preds)
        mae_old = float(np.mean(np.abs(old_a - preds)))
        mae_new = float(np.mean(np.abs(new_a - preds)))

        delta_r = r_new - r_old
        print(f"{mode_name:<20} {r_old:>8.3f} {r_new:>8.3f} {mae_old:>8.2f} {mae_new:>8.2f}  (delta r={delta_r:+.3f})")

print("\nNote: 'Old r' uses original judge scores, 'New r' uses transcript-only rejudged scores")
