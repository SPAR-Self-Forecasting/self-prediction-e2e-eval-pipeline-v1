"""YAML config loading and validation."""

from pathlib import Path

import yaml
from beartype import beartype

from code_predictions.types import ExperimentConfig, ModelSpec, SWEBenchConfig


def _build_model_spec(d: dict) -> ModelSpec:
    return ModelSpec(
        name=d["name"],
        api_string=d["api_string"],
        slug=d["slug"],
        extra_api_params=d.get("extra_api_params", {}),
    )


@beartype
def load_config(path: Path | str) -> ExperimentConfig:
    """Load and validate experiment config from a YAML file.

    The run directory is set to the parent directory of the config file.
    """
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f)

    swebench_raw = raw.get("swebench", {})
    swebench = SWEBenchConfig(
        dataset=swebench_raw.get("dataset", SWEBenchConfig.dataset),
        split=swebench_raw.get("split", SWEBenchConfig.split),
        n_instances=swebench_raw.get("n_instances", SWEBenchConfig.n_instances),
        seed=swebench_raw.get("seed", SWEBenchConfig.seed),
    )

    agent_models = [_build_model_spec(m) for m in raw["agent_models"]]
    forecaster_models = [_build_model_spec(m) for m in raw["forecaster_models"]]

    for label, models in [("agent_models", agent_models), ("forecaster_models", forecaster_models)]:
        slugs = [m.slug for m in models]
        dupes = sorted({s for s in slugs if slugs.count(s) > 1})
        if dupes:
            raise ValueError(
                f"Duplicate slugs in {label}: {dupes}. "
                "Each model entry needs a unique slug (e.g. append '-thinking' / '-nothinking')."
            )

    config = ExperimentConfig(
        swebench=swebench,
        agent_models=agent_models,
        forecaster_models=forecaster_models,
        summarization_model=raw["summarization_model"],
        n_rollouts=raw.get("n_rollouts", 10),
        step_limit=raw.get("step_limit", 250),
        compression_fractions=raw.get("compression_fractions", [0.5, 0.25]),
        forecast_max_retries=raw.get("forecast_max_retries", 3),
        max_workers=raw.get("max_workers", 1),
        max_rollout_workers=raw.get("max_rollout_workers", 1),
        prompt_variant_slugs=raw.get("prompt_variant_slugs", ["baseline"]),
        run_dir=path.parent.resolve(),
    )
    return config
