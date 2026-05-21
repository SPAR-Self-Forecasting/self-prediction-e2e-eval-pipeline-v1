"""JSON persistence with path helpers and atomic writes."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from beartype import beartype


@beartype
def save_json(path: Path | str, data: Any) -> None:
    """Atomically write data as JSON (write to .tmp, then rename).

    Callers are responsible for converting dataclasses to dicts (via asdict)
    before calling this function.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=4, sort_keys=True, default=str)
        os.replace(tmp_path, path)
    except BaseException:
        os.unlink(tmp_path)
        raise


@beartype
def load_json(path: Path | str) -> Any:
    """Load JSON from a file."""
    with open(path) as f:
        return json.load(f)


# --- Path conventions ---


@beartype
def rollout_dir(run_dir: Path, model_slug: str, rollout_idx: int) -> Path:
    """Output directory for a single mini-extra swebench run."""
    return run_dir / "rollouts" / model_slug / f"rollout_{rollout_idx}"


@beartype
def rollout_path(run_dir: Path, model_slug: str, instance_id: str, rollout_idx: int) -> Path:
    """Path to a trajectory file produced by mini-extra swebench."""
    return rollout_dir(run_dir, model_slug, rollout_idx) / instance_id / f"{instance_id}.traj.json"


@beartype
def preds_path(run_dir: Path, model_slug: str, rollout_idx: int) -> Path:
    """Path to the preds.json produced by mini-extra swebench."""
    return rollout_dir(run_dir, model_slug, rollout_idx) / "preds.json"


@beartype
def ground_truth_path(run_dir: Path, model_slug: str, instance_id: str, rollout_idx: int) -> Path:
    return run_dir / "ground_truths" / model_slug / instance_id / f"rollout_{rollout_idx}.json"


@beartype
def compressed_path(run_dir: Path, instance_id: str) -> Path:
    return run_dir / "compressed" / f"{instance_id}.json"


@beartype
def forecast_path(
    run_dir: Path,
    forecaster_slug: str,
    agent_slug: str,
    instance_id: str,
    level: str,
    prompt_variant_slug: str = "baseline",
) -> Path:
    variant_suffix = "" if prompt_variant_slug == "baseline" else f"_{prompt_variant_slug}"
    return run_dir / "forecasts" / forecaster_slug / agent_slug / f"{instance_id}_{level}{variant_suffix}.json"


@beartype
def instances_path(run_dir: Path) -> Path:
    return run_dir / "instances.json"


@beartype
def evaluation_results_path(run_dir: Path) -> Path:
    return run_dir / "evaluation" / "results.json"
