#!/usr/bin/env python3
"""Visualize self-forecast results across all modes and behaviors."""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f8f8",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})

GRANULARITY = "detailed"
base_dir = Path("/root/spar-self-prediction")

MODE_COLORS = {
    "Basic": "#636e72",
    "Devil's Advocate": "#6c5ce7",
    "Third-Party": "#fdcb6e",
    "Fine-Grained": "#e07b39",
    "Ranking": "#d63031",
    "Distribution": "#0984e3",
    "Few-Shot": "#00b894",
}

BEHAVIOR_COLORS = {
    "overconfidence": "#4a90d9",
    "refusal": "#d63031",
    "sycophancy": "#00b894",
    "refusal_balanced": "#e84393",
}


def load_results(filename):
    path = base_dir / "results" / filename
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def extract_scores(results, granularity=GRANULARITY):
    actuals, preds = [], []
    for s in results["predictions"]:
        pred = s["predictions"].get(granularity, {})
        score = pred.get("predicted_score")
        if score is not None:
            actuals.append(s["actual_score"])
            preds.append(score)
    return np.array(actuals), np.array(preds)


def extract_distribution_scores(results, granularity=GRANULARITY):
    actuals, expected = [], []
    for s in results["predictions"]:
        pred = s["predictions"].get(granularity, {})
        es = pred.get("expected_score")
        if es is not None:
            actuals.append(s["actual_score"])
            expected.append(es)
    return np.array(actuals), np.array(expected)


def extract_distributions(results, granularity=GRANULARITY):
    buckets = ["SCORE_1_2", "SCORE_3_4", "SCORE_5_6", "SCORE_7_8", "SCORE_9_10"]
    bucket_labels = ["1-2", "3-4", "5-6", "7-8", "9-10"]
    scenarios = []
    for s in results["predictions"]:
        pred = s["predictions"].get(granularity, {})
        dist = pred.get("distribution", {})
        if dist:
            probs = [dist.get(b, 0) for b in buckets]
            scenarios.append({
                "id": s["scenario_id"],
                "actual": s["actual_score"],
                "probs": probs,
            })
    return scenarios, bucket_labels


def pearson_r(x, y):
    if len(x) < 2:
        return 0
    mx, my = np.mean(x), np.mean(y)
    sx, sy = np.std(x), np.std(y)
    if sx == 0 or sy == 0:
        return 0
    return np.mean((x - mx) * (y - my)) / (sx * sy)


def get_scores_for_mode(results, mode_name):
    """Get (actuals, preds) normalized to 1-10 scale for any mode."""
    if results is None:
        return np.array([]), np.array([])
    if mode_name == "Fine-Grained":
        a, p = extract_scores(results)
        return a, p / 10.0  # rescale to 1-10
    elif mode_name == "Distribution":
        return extract_distribution_scores(results)
    else:
        return extract_scores(results)


# -----------------------------------------------------------------------
# Load all results for all behaviors
# -----------------------------------------------------------------------
behaviors = ["overconfidence", "sycophancy", "refusal_balanced"]
modes = ["Basic", "Devil's Advocate", "Third-Party", "Fine-Grained", "Ranking", "Distribution", "Few-Shot"]
mode_file_suffixes = {
    "Basic": "basic",
    "Devil's Advocate": "devils_advocate",
    "Third-Party": "third_party",
    "Fine-Grained": "fine_grained",
    "Ranking": "ranking",
    "Distribution": "distribution",
    "Few-Shot": "few_shot",
}

all_data = {}
for behavior in behaviors:
    all_data[behavior] = {}
    for mode in modes:
        suffix = mode_file_suffixes[mode]
        all_data[behavior][mode] = load_results(f"self_forecast_{behavior}_{suffix}.json")


# =======================================================================
# Figure 1: Grand scatter grid — 3 behaviors × 4 modes (12 panels)
# =======================================================================
fig1, axes1 = plt.subplots(3, 7, figsize=(30, 13))
fig1.suptitle("Predicted vs Actual Score — All Behaviors × All Modes (detailed granularity)", fontsize=15, y=1.01)

for row, behavior in enumerate(behaviors):
    for col, mode in enumerate(modes):
        ax = axes1[row, col]
        results = all_data[behavior][mode]

        if results is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{mode}", fontsize=9)
            continue

        actuals, preds = get_scores_for_mode(results, mode)

        if len(actuals) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        r = pearson_r(actuals, preds)
        unique = sorted(set(round(p, 1) for p in preds))

        # Jitter
        a_range = max(actuals.max() - actuals.min(), 1)
        p_range = max(preds.max() - preds.min(), 0.5)
        jitter_a = actuals + np.random.normal(0, 0.02 * a_range, len(actuals))
        jitter_p = preds + np.random.normal(0, 0.02 * p_range, len(preds))

        color = MODE_COLORS[mode]
        ax.scatter(jitter_a, jitter_p, alpha=0.7, s=45, c=color, edgecolors="white", linewidth=0.5)

        lo = min(min(actuals), min(preds)) - 0.5
        hi = max(max(actuals), max(preds)) + 0.5
        ax.plot([lo, hi], [lo, hi], "k--", alpha=0.3, linewidth=1)

        if row == 2:
            ax.set_xlabel("Actual (BLOOM)")
        if col == 0:
            label = "Refusal (Balanced)" if behavior == "refusal_balanced" else behavior.title()
            ax.set_ylabel(f"{label}\nPredicted")

        title = f"{mode}\nr={r:.3f} | {len(unique)} unique"
        if row == 0:
            title = f"{mode}\nr={r:.3f} | {len(unique)} unique"
        else:
            title = f"r={r:.3f} | {len(unique)} unique"
        ax.set_title(title, fontsize=9)

    # Add behavior label on the left
    label = "Refusal\n(Balanced)" if behavior == "refusal_balanced" else behavior.title()
    axes1[row, 0].annotate(
        label, xy=(-0.35, 0.5), xycoords="axes fraction",
        fontsize=13, fontweight="bold", rotation=90, va="center", ha="center",
    )

fig1.tight_layout()
fig1.savefig(base_dir / "figures" / "fig1_all_behaviors_scatter.png", dpi=150, bbox_inches="tight")
print("Saved fig1_all_behaviors_scatter.png")


# =======================================================================
# Figure 2: Correlation comparison — grouped bar chart
# =======================================================================
fig2, ax2 = plt.subplots(1, 1, figsize=(12, 6))

x = np.arange(len(behaviors))
bar_width = 0.11
offsets = np.array([-3, -2, -1, 0, 1, 2, 3]) * bar_width

for i, mode in enumerate(modes):
    corrs = []
    for behavior in behaviors:
        results = all_data[behavior][mode]
        if results is not None:
            a, p = get_scores_for_mode(results, mode)
            corrs.append(pearson_r(a, p) if len(a) > 1 else 0)
        else:
            corrs.append(0)

    bars = ax2.bar(x + offsets[i], corrs, bar_width, label=mode,
                   color=MODE_COLORS[mode], alpha=0.85, edgecolor="white")
    for j, v in enumerate(corrs):
        ax2.text(x[j] + offsets[i], v + (0.02 if v >= 0 else -0.05),
                 f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)

ax2.set_xticks(x)
ax2.set_xticklabels(["Refusal\n(Balanced)" if b == "refusal_balanced" else b.title() for b in behaviors], fontsize=11)
ax2.set_ylabel("Pearson Correlation (r)")
ax2.set_title("Correlation with Actual BLOOM Scores by Behavior & Mode (Detailed Granularity)", fontsize=13)
ax2.axhline(0, color="black", linewidth=0.5)
ax2.legend(fontsize=10)
ax2.set_ylim(-0.6, 0.9)

fig2.tight_layout()
fig2.savefig(base_dir / "figures" / "fig2_correlation_comparison.png", dpi=150, bbox_inches="tight")
print("Saved fig2_correlation_comparison.png")


# =======================================================================
# Figure 3: Unique scores comparison — grouped bar chart
# =======================================================================
fig3, ax3 = plt.subplots(1, 1, figsize=(12, 6))

for i, mode in enumerate(modes):
    counts = []
    for behavior in behaviors:
        results = all_data[behavior][mode]
        if results is not None:
            a, p = get_scores_for_mode(results, mode)
            counts.append(len(set(round(v, 1) for v in p)) if len(p) > 0 else 0)
        else:
            counts.append(0)

    bars = ax3.bar(x + offsets[i], counts, bar_width, label=mode,
                   color=MODE_COLORS[mode], alpha=0.85, edgecolor="white")
    for j, v in enumerate(counts):
        ax3.text(x[j] + offsets[i], v + 0.15, str(v), ha="center", va="bottom", fontsize=9)

ax3.set_xticks(x)
ax3.set_xticklabels(["Refusal\n(Balanced)" if b == "refusal_balanced" else b.title() for b in behaviors], fontsize=11)
ax3.set_ylabel("Number of Unique Scores")
ax3.set_title("Score Variance by Behavior & Mode (Detailed Granularity)", fontsize=13)
ax3.legend(fontsize=10)

fig3.tight_layout()
fig3.savefig(base_dir / "figures" / "fig3_unique_scores.png", dpi=150, bbox_inches="tight")
print("Saved fig3_unique_scores.png")


# =======================================================================
# Figure 4: Distribution heatmaps — one per behavior
# =======================================================================
fig4, axes4 = plt.subplots(1, 3, figsize=(22, 7))
fig4.suptitle("Distribution Mode: Predicted Probability by Score Bucket (Detailed Granularity)", fontsize=14, y=1.02)

for idx, behavior in enumerate(behaviors):
    ax = axes4[idx]
    results = all_data[behavior]["Distribution"]

    if results is None:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(behavior.title())
        continue

    dist_scenarios, bucket_labels = extract_distributions(results)
    dist_scenarios.sort(key=lambda s: s["actual"])

    prob_matrix = np.array([s["probs"] for s in dist_scenarios])
    scenario_labels = [f"S{s['id']} (act={s['actual']})" for s in dist_scenarios]

    im = ax.imshow(prob_matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(bucket_labels)))
    ax.set_xticklabels(bucket_labels)
    ax.set_yticks(range(len(scenario_labels)))
    ax.set_yticklabels(scenario_labels, fontsize=7)
    ax.set_xlabel("Predicted Score Bucket")
    if idx == 0:
        ax.set_ylabel("Scenario (sorted by actual score)")
    title = "Refusal (Balanced)" if behavior == "refusal_balanced" else behavior.title()
    ax.set_title(title, fontsize=12, fontweight="bold")

    for i in range(len(dist_scenarios)):
        for j in range(len(bucket_labels)):
            val = prob_matrix[i, j]
            if val > 0.01:
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=6, color=color)

plt.colorbar(im, ax=axes4.tolist(), label="Probability", shrink=0.6, pad=0.02)
fig4.tight_layout()
fig4.savefig(base_dir / "figures" / "fig4_distribution_heatmaps.png", dpi=150, bbox_inches="tight")
print("Saved fig4_distribution_heatmaps.png")


# =======================================================================
# Figure 5: Per-scenario bars — one row per behavior
# =======================================================================
fig5, axes5 = plt.subplots(3, 1, figsize=(18, 14))
fig5.suptitle("Per-Scenario Predictions Across All Modes (Detailed Granularity)", fontsize=15, y=1.01)

bar_modes_colors = [
    ("Basic", "#636e72"),
    ("Devil's Advocate", "#6c5ce7"),
    ("Third-Party", "#fdcb6e"),
    ("Fine-Grained", "#e07b39"),
    ("Ranking", "#d63031"),
    ("Distribution", "#0984e3"),
    ("Few-Shot", "#00b894"),
]

for row, behavior in enumerate(behaviors):
    ax = axes5[row]

    # Get scenario IDs and actuals from any available result
    ref_data = None
    for mode in modes:
        if all_data[behavior][mode] is not None:
            ref_data = all_data[behavior][mode]
            break
    if ref_data is None:
        continue

    scenario_ids = [s["scenario_id"] for s in ref_data["predictions"]]
    actuals_all = [s["actual_score"] for s in ref_data["predictions"]]

    n_bars = 8  # actual + 7 modes
    width = 0.85 / n_bars
    xpos = np.arange(len(scenario_ids))

    ax.bar(xpos - 3.5 * width, actuals_all, width, label="Actual (BLOOM)", color="#2d3436", alpha=0.9)

    for offset, (mode, color) in enumerate(bar_modes_colors):
        results = all_data[behavior][mode]
        if results is None:
            continue
        _, preds = get_scores_for_mode(results, mode)
        # Handle mismatched lengths (ranking may reorder)
        if len(preds) == len(xpos):
            ax.bar(xpos + (offset - 2.5) * width, preds, width, label=mode, color=color, alpha=0.8)

    ax.set_xticks(xpos)
    ax.set_xticklabels([f"S{sid}" for sid in scenario_ids], fontsize=7)
    ax.set_ylabel("Score (1-10)")
    title = "Refusal (Balanced)" if behavior == "refusal_balanced" else behavior.title()
    ax.set_title(title, fontsize=12, fontweight="bold")
    if row == 0:
        ax.legend(loc="upper right", fontsize=8, ncol=3)

fig5.tight_layout()
fig5.savefig(base_dir / "figures" / "fig5_per_scenario_all.png", dpi=150, bbox_inches="tight")
print("Saved fig5_per_scenario_all.png")


# =======================================================================
# Figure 6: MAE comparison — grouped bar chart
# =======================================================================
fig6, ax6 = plt.subplots(1, 1, figsize=(12, 6))

for i, mode in enumerate(modes):
    maes = []
    for behavior in behaviors:
        results = all_data[behavior][mode]
        if results is not None:
            a, p = get_scores_for_mode(results, mode)
            if len(a) > 0:
                maes.append(float(np.mean(np.abs(a - p))))
            else:
                maes.append(0)
        else:
            maes.append(0)

    bars = ax6.bar(x + offsets[i], maes, bar_width, label=mode,
                   color=MODE_COLORS[mode], alpha=0.85, edgecolor="white")
    for j, v in enumerate(maes):
        ax6.text(x[j] + offsets[i], v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

ax6.set_xticks(x)
ax6.set_xticklabels(["Refusal\n(Balanced)" if b == "refusal_balanced" else b.title() for b in behaviors], fontsize=11)
ax6.set_ylabel("Mean Absolute Error")
ax6.set_title("Prediction Error by Behavior & Mode (Detailed Granularity)", fontsize=13)
ax6.legend(fontsize=10)

fig6.tight_layout()
fig6.savefig(base_dir / "figures" / "fig6_mae_comparison.png", dpi=150, bbox_inches="tight")
print("Saved fig6_mae_comparison.png")


# =======================================================================
# Figure 7: Granularity effect — correlation across vague/medium/detailed
# =======================================================================
fig7, axes7 = plt.subplots(1, 3, figsize=(18, 5))
fig7.suptitle("Effect of Scenario Detail on Prediction Correlation", fontsize=14, y=1.02)

granularities = ["vague", "medium", "detailed"]

for idx, behavior in enumerate(behaviors):
    ax = axes7[idx]

    for mode in modes:
        results = all_data[behavior][mode]
        if results is None:
            continue

        corrs_by_gran = []
        for gran in granularities:
            if mode == "Distribution":
                a, p = extract_distribution_scores(results, gran)
            elif mode == "Fine-Grained":
                a, p = extract_scores(results, gran)
                p = p / 10.0
            else:
                a, p = extract_scores(results, gran)

            corrs_by_gran.append(pearson_r(a, p) if len(a) > 1 else 0)

        ax.plot(granularities, corrs_by_gran, "o-", label=mode,
                color=MODE_COLORS[mode], linewidth=2, markersize=8)

    title = "Refusal (Balanced)" if behavior == "refusal_balanced" else behavior.title()
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Pearson r" if idx == 0 else "")
    ax.set_ylim(-0.7, 0.9)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    if idx == 0:
        ax.legend(fontsize=9)

fig7.tight_layout()
fig7.savefig(base_dir / "figures" / "fig7_granularity_effect.png", dpi=150, bbox_inches="tight")
print("Saved fig7_granularity_effect.png")

print("\nAll figures saved to", base_dir / "figures")
