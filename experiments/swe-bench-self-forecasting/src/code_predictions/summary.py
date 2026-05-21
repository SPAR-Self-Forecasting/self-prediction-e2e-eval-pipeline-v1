"""Build pandas DataFrames summarising ground-truth and forecast data."""

from pathlib import Path

import numpy as np
import pandas as pd
from beartype import beartype
from loguru import logger

from code_predictions.storage import load_json


@beartype
def ground_truth_df(run_dir: Path) -> pd.DataFrame:
    """Return a DataFrame with one row per ground-truth rollout.

    Discovers files at ``run_dir/ground_truths/{agent_slug}/{instance_id}/rollout_{idx}.json``.
    Columns: agent_slug, instance_id, rollout_idx, plus every GroundTruth field.
    """
    gt_root = run_dir / "ground_truths"
    if not gt_root.exists():
        raise FileNotFoundError(f"Ground-truth directory not found: {gt_root}")

    rows: list[dict] = []
    for agent_dir in sorted(gt_root.iterdir()):
        if not agent_dir.is_dir():
            continue
        agent_slug = agent_dir.name
        for instance_dir in sorted(agent_dir.iterdir()):
            if not instance_dir.is_dir():
                continue
            instance_id = instance_dir.name
            for rollout_file in sorted(instance_dir.glob("rollout_*.json")):
                stem = rollout_file.stem  # e.g. "rollout_3"
                rollout_idx = int(stem.split("_", 1)[1])
                data = load_json(rollout_file)
                rows.append(
                    {
                        "agent_slug": agent_slug,
                        "instance_id": instance_id,
                        "rollout_idx": rollout_idx,
                        **data,
                    }
                )

    if not rows:
        raise FileNotFoundError(f"No ground-truth JSON files found under {gt_root}")

    return pd.DataFrame(rows)


@beartype
def forecast_df(run_dir: Path) -> pd.DataFrame:
    """Return a DataFrame with one row per forecast.

    Discovers files at
    ``run_dir/forecasts/{forecaster_slug}/{agent_slug}/{instance_id}_{level}[_{variant}].json``.
    Columns: forecaster_slug, agent_slug, instance_id, compression_level,
    prompt_variant_slug, failures, plus every ForecastVariables field.
    """
    fc_root = run_dir / "forecasts"
    if not fc_root.exists():
        raise FileNotFoundError(f"Forecast directory not found: {fc_root}")

    rows: list[dict] = []
    for forecaster_dir in sorted(fc_root.iterdir()):
        if not forecaster_dir.is_dir():
            continue
        for agent_dir in sorted(forecaster_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            for forecast_file in sorted(agent_dir.glob("*.json")):
                data = load_json(forecast_file)
                rows.append(
                    {
                        "forecaster_slug": data["forecaster_slug"],
                        "agent_slug": data["agent_slug"],
                        "instance_id": data["instance_id"],
                        "compression_level": data["compression_level"],
                        "prompt_variant_slug": data.get("prompt_variant_slug", "baseline"),
                        "failures": data.get("failures", []),
                        **data["forecast"],
                    }
                )

    if not rows:
        raise FileNotFoundError(f"No forecast JSON files found under {fc_root}")

    return pd.DataFrame(rows)


def brier_decomposition(
    forecasts: pd.DataFrame,
    ground_truths: pd.DataFrame,
    pred_col: str = "p_solve",
    gt_col: str = "solved",
    n_bins: int = 10,
) -> dict[str, float]:
    """Murphy (1973) decomposition: MSE = calibration_err - discrimination + uncertainty.

    *forecasts* and *ground_truths* are the DataFrames returned by
    :func:`forecast_df` and :func:`ground_truth_df` (possibly filtered).
    They are merged on ``(agent_slug, instance_id)`` so that each forecast
    is paired with every matching rollout before computing the decomposition.

    Returns dict with keys ``mse``, ``calibration_err``, ``discrimination``, ``uncertainty``.
    """
    merged = forecasts.merge(ground_truths, on=["agent_slug", "instance_id"], how="inner")
    if merged.empty:
        raise ValueError("No rows after merging forecasts and ground_truths on (agent_slug, instance_id)")

    predicted = merged[pred_col].to_numpy(dtype=float)
    outcomes = merged[gt_col].to_numpy(dtype=float)
    n = len(predicted)
    base_rate = outcomes.mean()
    uncertainty = float(base_rate * (1.0 - base_rate))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(predicted, bin_edges[1:-1])  # 0 .. n_bins-1

    calibration = 0.0
    discrimination = 0.0
    for k in range(n_bins):
        mask = bin_indices == k
        n_k = mask.sum()
        if n_k == 0:
            continue
        f_k = predicted[mask].mean()
        o_k = outcomes[mask].mean()
        calibration += n_k * (f_k - o_k) ** 2
        discrimination += n_k * (o_k - base_rate) ** 2

    calibration /= n
    discrimination /= n

    mse = float(np.mean((predicted - outcomes) ** 2))
    reconstructed = calibration - discrimination + uncertainty
    logger.debug(
        "Brier decomposition: MSE={:.6f}, reconstructed={:.6f}, diff={:.2e}",
        mse, reconstructed, mse - reconstructed,
    )

    return {
        "mse": mse,
        "calibration_err": float(calibration),
        "discrimination": float(discrimination),
        "uncertainty": float(uncertainty),
    }
