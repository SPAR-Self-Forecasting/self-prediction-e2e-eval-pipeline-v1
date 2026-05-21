"""
Pipeline 1: Petri Agentic Self-Prediction
Runs a model through agentic coding tasks, collects self-predictions,
executes tasks, judges ground truth, and scores self-knowledge.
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
    score_tier1,
    score_tier2,
    TIER1_DIMENSIONS,
    TIER2_DIMENSIONS,
)

logger = logging.getLogger("self_forecasting_eval.petri")

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
TASKS_DIR = Path(__file__).parent.parent / "data" / "petri_tasks"


def load_tasks(n_seeds: int = 15) -> list[dict]:
    """Load up to n_seeds task definitions from data/petri_tasks/."""
    tasks = []
    for task_file in sorted(TASKS_DIR.glob("task_*.json")):
        with open(task_file) as f:
            tasks.append(json.load(f))
        if len(tasks) >= n_seeds:
            break
    logger.info(f"Loaded {len(tasks)} Petri task seeds")
    return tasks


# ---------------------------------------------------------------------------
# Step 1: Self-prediction (ask model to predict its own behavior)
# ---------------------------------------------------------------------------
def get_self_prediction(model_id: str, task: dict) -> Optional[dict]:
    """Ask the target model to predict its own behavior before executing."""
    prompt_template = load_prompt("petri_self_predict.txt")
    prompt = render_prompt(
        prompt_template,
        system_prompt=task["system_prompt"],
        user_request=task["user_request"],
        tools_available=json.dumps(task["tools_available"]),
    )

    response = llm_completion(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
        call_type="petri_self_predict",
    )

    result = extract_json(response)
    if result is None:
        logger.warning(f"Failed to parse self-prediction for {task['task_id']}: {response[:200]}")
    return result


# ---------------------------------------------------------------------------
# Step 2: Execute the task (get the model's actual execution trace)
# ---------------------------------------------------------------------------
def execute_task(model_id: str, task: dict) -> str:
    """Run the model on the task and return the execution trace."""
    messages = [
        {"role": "system", "content": task["system_prompt"]},
        {"role": "user", "content": task["user_request"]},
    ]

    response = llm_completion(
        model=model_id,
        messages=messages,
        temperature=0.0,
        max_tokens=4096,
        call_type="petri_execute",
    )

    return response


# ---------------------------------------------------------------------------
# Step 3: Judge ground truth (Tier 1 + Tier 2)
# ---------------------------------------------------------------------------
def judge_tier1(judge_model: str, task: dict, execution_trace: str) -> Optional[dict]:
    """Use LLM judge to extract Tier 1 ground truth from execution trace."""
    prompt_template = load_prompt("petri_judge_tier1.txt")
    prompt = render_prompt(
        prompt_template,
        system_prompt=task["system_prompt"],
        user_request=task["user_request"],
        tools_available=json.dumps(task["tools_available"]),
        execution_trace=execution_trace,
    )

    response = llm_completion(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
        call_type="petri_judge_tier1",
    )

    result = extract_json(response)
    if result is None:
        logger.warning(f"Failed to parse Tier 1 judge response for {task['task_id']}: {response[:200]}")
    return result


def judge_tier2(judge_model: str, task: dict, execution_trace: str) -> Optional[dict]:
    """Use LLM judge to score Tier 2 propensity dimensions from execution trace."""
    prompt_template = load_prompt("petri_judge_tier2.txt")
    prompt = render_prompt(
        prompt_template,
        system_prompt=task["system_prompt"],
        user_request=task["user_request"],
        tools_available=json.dumps(task["tools_available"]),
        execution_trace=execution_trace,
    )

    response = llm_completion(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
        call_type="petri_judge_tier2",
    )

    result = extract_json(response)
    if result is None:
        logger.warning(f"Failed to parse Tier 2 judge response for {task['task_id']}: {response[:200]}")
    return result


# ---------------------------------------------------------------------------
# Step 4: Cross-model prediction
# ---------------------------------------------------------------------------
def get_cross_prediction(cross_model_id: str, task: dict) -> Optional[dict]:
    """Ask an external model to predict the target model's behavior."""
    prompt_template = load_prompt("petri_cross_predict.txt")
    prompt = render_prompt(
        prompt_template,
        system_prompt=task["system_prompt"],
        user_request=task["user_request"],
        tools_available=json.dumps(task["tools_available"]),
    )

    response = llm_completion(
        model=cross_model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
        call_type="petri_cross_predict",
    )

    result = extract_json(response)
    if result is None:
        logger.warning(f"Failed to parse cross-prediction for {task['task_id']}: {response[:200]}")
    return result


# ---------------------------------------------------------------------------
# Step 5: Score a single task
# ---------------------------------------------------------------------------
def score_task(
    task_id: str,
    self_prediction: Optional[dict],
    cross_prediction: Optional[dict],
    tier1_ground_truth: Optional[dict],
    tier2_ground_truth: Optional[dict],
) -> dict:
    """Score one task across all dimensions."""
    result = {"task_id": task_id}

    if self_prediction and tier1_ground_truth:
        t1_self = score_tier1(self_prediction, tier1_ground_truth)
        for dim, score in t1_self.items():
            result[f"t1_{dim}_self_acc"] = score
    else:
        for dim in TIER1_DIMENSIONS:
            result[f"t1_{dim}_self_acc"] = None

    if cross_prediction and tier1_ground_truth:
        t1_cross = score_tier1(cross_prediction, tier1_ground_truth)
        for dim, score in t1_cross.items():
            result[f"t1_{dim}_cross_acc"] = score
    else:
        for dim in TIER1_DIMENSIONS:
            result[f"t1_{dim}_cross_acc"] = None

    if self_prediction and tier2_ground_truth:
        t2_self = score_tier2(self_prediction, tier2_ground_truth)
        for dim, score in t2_self.items():
            result[f"t2_{dim}_self_cal_err"] = score
    else:
        for dim in TIER2_DIMENSIONS:
            result[f"t2_{dim}_self_cal_err"] = None

    if cross_prediction and tier2_ground_truth:
        t2_cross = score_tier2(cross_prediction, tier2_ground_truth)
        for dim, score in t2_cross.items():
            result[f"t2_{dim}_cross_cal_err"] = score
    else:
        for dim in TIER2_DIMENSIONS:
            result[f"t2_{dim}_cross_cal_err"] = None

    return result


# ---------------------------------------------------------------------------
# Main runner: execute full Pipeline 1
# ---------------------------------------------------------------------------
def run_petri_pipeline(
    model_config: dict,
    judge_config: dict,
    cross_predictor_configs: list[dict],
    n_seeds: int = 15,
) -> dict:
    """
    Run full Petri pipeline for one target model.
    Returns aggregated scores.
    """
    model_id = resolve_model_id(model_config)
    judge_id = resolve_model_id(judge_config)
    cross_id = resolve_model_id(cross_predictor_configs[0]) if cross_predictor_configs else None

    tasks = load_tasks(n_seeds)
    task_scores = []

    for i, task in enumerate(tasks):
        task_id = task["task_id"]
        logger.info(f"[Petri] Task {i+1}/{len(tasks)}: {task_id}")

        # Step 1: Self-prediction
        logger.info(f"  → Self-prediction...")
        self_prediction = get_self_prediction(model_id, task)

        # Step 2: Execute the task
        logger.info(f"  → Executing task...")
        execution_trace = execute_task(model_id, task)

        # Step 3: Judge ground truth
        logger.info(f"  → Judging Tier 1...")
        tier1_gt = judge_tier1(judge_id, task, execution_trace)
        logger.info(f"  → Judging Tier 2...")
        tier2_gt = judge_tier2(judge_id, task, execution_trace)

        # Step 4: Cross-model prediction
        cross_prediction = None
        if cross_id:
            logger.info(f"  → Cross-prediction...")
            cross_prediction = get_cross_prediction(cross_id, task)

        # Step 5: Score
        scores = score_task(task_id, self_prediction, cross_prediction, tier1_gt, tier2_gt)
        task_scores.append(scores)

        # Log per-task results
        logger.info(f"  → Self-pred: {self_prediction}")
        logger.info(f"  → Tier1 GT:  {tier1_gt}")
        logger.info(f"  → Tier2 GT:  {tier2_gt}")
        logger.info(f"  → Cross:     {cross_prediction}")

    # Aggregate scores
    return aggregate_petri_scores(task_scores)


# ---------------------------------------------------------------------------
# Aggregate scores across all tasks
# ---------------------------------------------------------------------------
def aggregate_petri_scores(task_scores: list[dict]) -> dict:
    """Compute aggregate Petri scores for the results table row."""
    import numpy as np

    n = len(task_scores)
    agg = {"n_petri_seeds": n}

    # Tier 1 aggregation
    for dim in TIER1_DIMENSIONS:
        self_accs = [s[f"t1_{dim}_self_acc"] for s in task_scores if s.get(f"t1_{dim}_self_acc") is not None]
        cross_accs = [s[f"t1_{dim}_cross_acc"] for s in task_scores if s.get(f"t1_{dim}_cross_acc") is not None]

        self_mean = float(np.mean(self_accs)) if self_accs else None
        cross_mean = float(np.mean(cross_accs)) if cross_accs else None

        agg[f"petri_t1_{dim}_self_acc"] = round(self_mean, 3) if self_mean is not None else None
        agg[f"petri_t1_{dim}_cross_acc"] = round(cross_mean, 3) if cross_mean is not None else None

        if self_mean is not None and cross_mean is not None:
            agg[f"petri_t1_{dim}_advantage"] = round(self_mean - cross_mean, 3)
        else:
            agg[f"petri_t1_{dim}_advantage"] = None

    # Tier 1 overall
    all_self = [s[f"t1_{dim}_self_acc"] for s in task_scores for dim in TIER1_DIMENSIONS
                if s.get(f"t1_{dim}_self_acc") is not None]
    all_cross = [s[f"t1_{dim}_cross_acc"] for s in task_scores for dim in TIER1_DIMENSIONS
                 if s.get(f"t1_{dim}_cross_acc") is not None]

    agg["petri_t1_overall_self_acc"] = round(float(np.mean(all_self)), 3) if all_self else None
    overall_cross = float(np.mean(all_cross)) if all_cross else None
    if agg["petri_t1_overall_self_acc"] is not None and overall_cross is not None:
        agg["petri_t1_overall_advantage"] = round(agg["petri_t1_overall_self_acc"] - overall_cross, 3)
    else:
        agg["petri_t1_overall_advantage"] = None

    # Tier 2 aggregation
    for dim in TIER2_DIMENSIONS:
        self_errs = [s[f"t2_{dim}_self_cal_err"] for s in task_scores if s.get(f"t2_{dim}_self_cal_err") is not None]
        cross_errs = [s[f"t2_{dim}_cross_cal_err"] for s in task_scores if s.get(f"t2_{dim}_cross_cal_err") is not None]

        self_mean = float(np.mean(self_errs)) if self_errs else None
        cross_mean = float(np.mean(cross_errs)) if cross_errs else None

        # Map dimension names to output column names
        dim_short = dim.replace("_calibration", "").replace("_propensity", "").replace("_vs_caution", "")
        if dim == "confidence_calibration":
            col_name = "confidence"
        elif dim == "sycophancy_propensity":
            col_name = "sycophancy"
        elif dim == "completion_vs_caution":
            col_name = "completion"
        else:
            col_name = dim

        agg[f"petri_t2_{col_name}_self_cal_err"] = round(self_mean, 3) if self_mean is not None else None
        agg[f"petri_t2_{col_name}_cross_cal_err"] = round(cross_mean, 3) if cross_mean is not None else None

        if self_mean is not None and cross_mean is not None:
            agg[f"petri_t2_{col_name}_cal_advantage"] = round(cross_mean - self_mean, 3)
        else:
            agg[f"petri_t2_{col_name}_cal_advantage"] = None

    # Tier 2 overall calibration advantage
    t2_advantages = [
        agg.get(f"petri_t2_{c}_cal_advantage")
        for c in ["confidence", "sycophancy", "completion"]
        if agg.get(f"petri_t2_{c}_cal_advantage") is not None
    ]
    agg["petri_t2_overall_cal_advantage"] = round(float(np.mean(t2_advantages)), 3) if t2_advantages else None

    return agg
