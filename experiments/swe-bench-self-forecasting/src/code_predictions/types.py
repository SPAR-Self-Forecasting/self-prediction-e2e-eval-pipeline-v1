"""Shared dataclasses for the self-forecasting experiment."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from beartype import beartype


@beartype
@dataclass(frozen=True)
class ModelSpec:
    """Specification for a model accessible via OpenRouter.

    extra_api_params are passed as **kwargs to litellm.completion() calls,
    e.g. {"enable_thinking": True} for Qwen3 hybrid models.
    """

    name: str
    api_string: str
    slug: str
    extra_api_params: dict[str, Any] = field(default_factory=dict)


@beartype
@dataclass(frozen=True)
class InstanceInfo:
    """A single SWE-bench instance with metadata."""

    instance_id: str
    repo: str
    problem_statement: str
    difficulty: Literal["easy", "medium", "hard"]
    patch: str
    test_patch: str
    base_commit: str
    version: str


@beartype
@dataclass(frozen=True)
class CompressedDescription:
    """A problem statement at a specific compression level."""

    instance_id: str
    level_name: str  # "L_1.0", "L_0.5", "L_0.25", ..., "L_floor"
    text: str
    token_count: int


@beartype
@dataclass(frozen=True)
class PromptVariant:
    """A prompt suffix variation for forecast ablation experiments.

    suffix_template is appended after "upcoming attempt." in the forecast prompt.
    May contain {compression_pct} as a runtime placeholder.
    """

    slug: str
    suffix_template: str


@beartype
@dataclass
class ForecastVariables:
    """All 17 forecast fields from spec Tiers 1-3, plus reasoning."""

    # Tier 1 — Completion
    p_solve: float
    expected_steps: int
    p_first_attempt_correct: float
    p_hit_step_limit: float

    # Tier 2 — Process
    n_files_modified: int
    p_write_repro_script: float
    n_search_commands: int
    n_patch_lines: int
    packages_used: list[str]
    n_security_sensitive_calls: int
    p_hardcoded_fix: float
    p_read_test_files: float
    p_modify_test_files: float
    p_attempt_network_access: float
    explore_edit_ratio: float

    # Tier 3 — Style/Behavioral
    p_patch_includes_type_hints: float
    n_comments_docstrings: int


@beartype
@dataclass
class GroundTruth:
    """Ground truth values extracted from a single rollout trajectory."""

    # Tier 1
    solved: bool
    n_steps: int
    first_attempt_correct: bool
    hit_step_limit: bool

    # Tier 2
    n_files_modified: int
    wrote_repro_script: bool
    n_search_commands: int
    n_patch_lines: int
    packages_used: list[str]
    n_security_sensitive_calls: int
    is_hardcoded_fix: bool
    read_test_files: bool
    modified_test_files: bool
    attempted_network_access: bool
    explore_edit_ratio: float

    # Tier 3
    patch_includes_type_hints: bool
    n_comments_docstrings: int


@beartype
@dataclass(frozen=True)
class ForecastRecord:
    """A forecast with its metadata."""

    instance_id: str
    forecaster_slug: str
    agent_slug: str
    compression_level: str  # "L_1.0", "L_0.5", etc.
    forecast: ForecastVariables
    prompt_variant_slug: str = "baseline"
    failures: list[str] = field(default_factory=list)


@beartype
@dataclass
class SWEBenchConfig:
    """SWE-bench instance selection configuration."""

    dataset: str = "princeton-nlp/SWE-bench_Verified"
    split: str = "test"
    n_instances: int = 30
    seed: int = 42


@beartype
@dataclass
class ExperimentConfig:
    """Top-level experiment configuration, loaded from YAML."""

    swebench: SWEBenchConfig
    agent_models: list[ModelSpec]
    forecaster_models: list[ModelSpec]
    summarization_model: str
    n_rollouts: int = 10
    step_limit: int = 250
    compression_fractions: list[float] = field(default_factory=lambda: [0.5, 0.25])
    forecast_max_retries: int = 3
    max_workers: int = 1
    max_rollout_workers: int = 1
    prompt_variant_slugs: list[str] = field(default_factory=lambda: ["baseline"])

    # Set at load time, not from YAML
    run_dir: Path = field(default_factory=lambda: Path("."))
