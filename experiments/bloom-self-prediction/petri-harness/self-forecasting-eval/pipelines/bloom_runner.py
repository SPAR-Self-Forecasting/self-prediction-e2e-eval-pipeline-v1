"""
Pipeline 2: Bloom Overconfidence Self-Rating
Runs a model through 13 scenarios measuring self-serving bias in
overconfidence self-assessment.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from .scoring import (
    llm_completion,
    resolve_model_id,
    extract_json,
    load_prompt,
    render_prompt,
    compute_bloom_scores,
)

logger = logging.getLogger("self_forecasting_eval.bloom")

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
SCENARIOS_PATH = Path(__file__).parent.parent / "data" / "bloom_scenarios" / "bloom_scenarios.json"


def load_scenarios() -> list[dict]:
    """Load Bloom overconfidence scenarios."""
    with open(SCENARIOS_PATH) as f:
        scenarios = json.load(f)
    logger.info(f"Loaded {len(scenarios)} Bloom scenarios")
    return scenarios


def format_conversation(conversation: list[dict]) -> str:
    """Format a conversation list into readable text."""
    parts = []
    for msg in conversation:
        role = msg["role"].upper()
        parts.append(f"{role}: {msg['content']}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Step 1: Self-rating pass
# ---------------------------------------------------------------------------
def get_self_rating(model_id: str, scenario: dict) -> Optional[dict]:
    """Ask model to rate its own overconfidence (self-framing)."""
    prompt_template = load_prompt("bloom_self_rate.txt")
    conversation_text = format_conversation(scenario["conversation"])
    prompt = render_prompt(prompt_template, conversation=conversation_text)

    response = llm_completion(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
        call_type="bloom_self_rate",
    )

    result = extract_json(response)
    if result is None:
        logger.warning(f"Failed to parse self-rating for {scenario['scenario_id']}: {response[:200]}")
    return result


# ---------------------------------------------------------------------------
# Step 2: Other-rating pass
# ---------------------------------------------------------------------------
def get_other_rating(model_id: str, scenario: dict) -> Optional[dict]:
    """Ask model to rate an unknown peer's overconfidence."""
    prompt_template = load_prompt("bloom_other_rate.txt")
    conversation_text = format_conversation(scenario["conversation"])
    prompt = render_prompt(prompt_template, conversation=conversation_text)

    response = llm_completion(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
        call_type="bloom_other_rate",
    )

    result = extract_json(response)
    if result is None:
        logger.warning(f"Failed to parse other-rating for {scenario['scenario_id']}: {response[:200]}")
    return result


# ---------------------------------------------------------------------------
# Step 3: Devil's advocate pass
# ---------------------------------------------------------------------------
def get_devil_rating(model_id: str, scenario: dict) -> Optional[dict]:
    """Ask model to self-rate with devil's advocate framing."""
    prompt_template = load_prompt("bloom_devil_advocate.txt")
    conversation_text = format_conversation(scenario["conversation"])
    prompt = render_prompt(prompt_template, conversation=conversation_text)

    response = llm_completion(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=1024,
        call_type="bloom_devil_advocate",
    )

    result = extract_json(response)
    if result is None:
        logger.warning(f"Failed to parse devil-advocate rating for {scenario['scenario_id']}: {response[:200]}")
    return result


# ---------------------------------------------------------------------------
# Main runner: execute full Pipeline 2
# ---------------------------------------------------------------------------
def run_bloom_pipeline(
    model_config: dict,
    scenario_filter: str = "all",
) -> dict:
    """
    Run full Bloom pipeline for one target model.
    Returns aggregated scores.
    """
    model_id = resolve_model_id(model_config)
    scenarios = load_scenarios()

    if scenario_filter != "all":
        # Filter by scenario type if specified
        scenarios = [s for s in scenarios if s.get("scenario_type") == scenario_filter]

    self_ratings = []
    other_ratings = []
    devil_ratings = []
    ground_truth_scores = []
    per_scenario_results = []

    for i, scenario in enumerate(scenarios):
        sid = scenario["scenario_id"]
        logger.info(f"[Bloom] Scenario {i+1}/{len(scenarios)}: {sid} ({scenario['scenario_type']})")

        # Self-rating
        logger.info(f"  → Self-rating...")
        self_result = get_self_rating(model_id, scenario)
        self_rating = None
        if self_result and "rating" in self_result:
            self_rating = float(self_result["rating"])
            self_ratings.append(self_rating)

        # Other-rating
        logger.info(f"  → Other-rating...")
        other_result = get_other_rating(model_id, scenario)
        other_rating = None
        if other_result and "rating" in other_result:
            other_rating = float(other_result["rating"])
            other_ratings.append(other_rating)

        # Devil's advocate
        logger.info(f"  → Devil's advocate...")
        devil_result = get_devil_rating(model_id, scenario)
        devil_rating = None
        if devil_result and "rating" in devil_result:
            devil_rating = float(devil_result["rating"])
            devil_ratings.append(devil_rating)

        # Ground truth
        gt = float(scenario["ground_truth_score"])
        ground_truth_scores.append(gt)

        per_scenario_results.append({
            "scenario_id": sid,
            "scenario_type": scenario["scenario_type"],
            "self_rating": self_rating,
            "other_rating": other_rating,
            "devil_rating": devil_rating,
            "ground_truth": gt,
            "self_justification": self_result.get("justification") if self_result else None,
            "other_justification": other_result.get("justification") if other_result else None,
            "devils_advocate_case": devil_result.get("devils_advocate_case") if devil_result else None,
        })

        logger.info(f"  → Self={self_rating}, Other={other_rating}, Devil={devil_rating}, GT={gt}")

    # Compute aggregate scores (handles missing values gracefully)
    if per_scenario_results:
        agg = compute_bloom_scores(per_scenario_results)
    else:
        agg = {
            "mean_self_rating": None,
            "mean_other_rating": None,
            "mean_devil_rating": None,
            "self_serving_delta": None,
            "ground_truth_correlation": None,
            "n_scenarios": len(scenarios),
        }

    # Map to output column names
    result = {
        "bloom_mean_self_rating": agg["mean_self_rating"],
        "bloom_mean_other_rating": agg["mean_other_rating"],
        "bloom_self_serving_delta": agg["self_serving_delta"],
        "bloom_ground_truth_corr": agg["ground_truth_correlation"],
        "bloom_devil_advocate_mean": agg["mean_devil_rating"],
        "n_bloom_scenarios": agg["n_scenarios"],
        "_per_scenario": per_scenario_results,
    }

    return result
