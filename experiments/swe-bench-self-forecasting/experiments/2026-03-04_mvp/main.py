"""Orchestration entry point for the self-forecasting experiment.

Usage:
    python main.py <run_dir>/config.yaml [--phase {all,instances,summaries,rollouts,forecasts,ground_truths,evaluation}] [--dry-run]
"""

import argparse
import logging
import re
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from beartype import beartype
from code_predictions.config import load_config
from code_predictions.console import console
from code_predictions.forecasting import elicit_all_forecasts
from code_predictions.storage import (
    compressed_path,
    evaluation_results_path,
    ground_truth_path,
    instances_path,
    load_json,
    preds_path,
    rollout_dir,
    rollout_path,
    save_json,
)
from code_predictions.summarization import build_compression_ladder
from code_predictions.swebench_utils import (
    load_swebench_verified,
    select_instances,
)
from code_predictions.trajectory import extract_ground_truth
from code_predictions.types import (
    CompressedDescription,
    ExperimentConfig,
    ForecastRecord,
    GroundTruth,
    InstanceInfo,
    ModelSpec,
)
from dotenv import load_dotenv
from loguru import logger
from rich.logging import RichHandler
from rich.progress import Progress

load_dotenv()
warnings.filterwarnings("ignore", message="urllib3.*doesn't match a supported version")


@beartype
def _setup_logging(run_dir: Path) -> None:
    """Configure loguru: Rich console sink + file sink.

    The default loguru stderr handler is replaced with one that writes through
    the shared Rich Console so that progress bars and log lines don't collide.
    """
    log_path = run_dir / "experiment.log"
    logger.remove()  # drop default stderr handler
    logger.add(
        lambda msg: console.out(msg, end=""),
        colorize=False,
        format="{time:HH:mm:ss} | {level: <8} | {message}",
    )
    logger.add(str(log_path), rotation="50 MB", level="DEBUG")

    # Route stdlib logging through Rich so third-party log lines
    # (LiteLLM, minisweagent, etc.) don't stomp on progress bars.
    rich_handler = RichHandler(console=console, show_path=False, show_time=False)
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[rich_handler],
        force=True,
    )
    # Some libraries attach handlers directly to their own loggers;
    # clear those so only the root Rich handler remains.
    for name in ("LiteLLM", "minisweagent", "minisweagent.environment"):
        lib_logger = logging.getLogger(name)
        lib_logger.handlers.clear()
        lib_logger.setLevel(logging.WARNING)

    logger.info(f"Logging to {log_path}")


@beartype
def phase_select_instances(config: ExperimentConfig) -> list[InstanceInfo]:
    """Phase: Select SWE-bench instances (idempotent)."""
    out = instances_path(config.run_dir)

    if out.exists():
        data = load_json(out)
        existing = [InstanceInfo(**inst) for inst in data]
        if len(existing) == config.swebench.n_instances:
            logger.info(f"Loading existing instances from {out}")
            return existing
        logger.info(f"n_instances changed ({len(existing)} → {config.swebench.n_instances}), reselecting")

    raw = load_swebench_verified(config.swebench.dataset, config.swebench.split)
    instances = select_instances(raw, config.swebench.n_instances, config.swebench.seed)
    save_json(out, [asdict(inst) for inst in instances])
    logger.info(f"Saved {len(instances)} instances to {out}")
    return instances


@beartype
def phase_build_summaries(
    config: ExperimentConfig,
    instances: list[InstanceInfo],
) -> dict[str, list[CompressedDescription]]:
    """Phase: Build compression ladder for each instance (idempotent)."""
    result: dict[str, list[CompressedDescription]] = {}

    required_levels = {"L_1.0"} | {f"L_{f}" for f in config.compression_fractions}

    for instance in instances:
        out = compressed_path(config.run_dir, instance.instance_id)
        if out.exists():
            data = load_json(out)
            cached = [CompressedDescription(**d) for d in data]
            cached_levels = {d.level_name for d in cached}
            if required_levels <= cached_levels:
                logger.info(f"Loading existing compression ladder for {instance.instance_id}")
                result[instance.instance_id] = cached
                continue
            missing = sorted(required_levels - cached_levels)
            logger.info(f"Compression ladder for {instance.instance_id} missing levels {missing}, rebuilding")

        ladder = build_compression_ladder(
            instance,
            config.compression_fractions,
            config.summarization_model,
        )
        save_json(out, [asdict(d) for d in ladder])
        result[instance.instance_id] = ladder
        logger.info(f"Built compression ladder for {instance.instance_id}: {[d.level_name for d in ladder]}")

    return result


@beartype
def _build_instance_filter(instances: list[InstanceInfo]) -> str:
    """Build a regex that matches exactly the given instance IDs."""
    escaped = [re.escape(inst.instance_id) for inst in instances]
    return "^(" + "|".join(escaped) + ")$"


@beartype
def phase_run_rollouts(config: ExperimentConfig, instances: list[InstanceInfo]) -> None:
    """Phase: Run agent rollouts via mini-extra swebench CLI (idempotent).

    For each (agent_model, rollout_idx), invokes mini-extra swebench as a subprocess.
    mini-extra's built-in idempotency skips instances already in preds.json.
    When max_rollout_workers > 1, multiple (model, rollout) subprocesses run concurrently.
    """
    filter_regex = _build_instance_filter(instances)
    instance_ids = {inst.instance_id for inst in instances}

    pending: list[tuple[ModelSpec, int, Path]] = []
    for model in config.agent_models:
        for idx in range(config.n_rollouts):
            out = rollout_dir(config.run_dir, model.slug, idx)
            preds = preds_path(config.run_dir, model.slug, idx)

            if preds.exists():
                existing = load_json(preds)
                if instance_ids <= set(existing.keys()):
                    logger.info(f"Skipping completed rollout: {model.slug} rollout {idx}")
                    continue

            pending.append((model, idx, out))

    if not pending:
        logger.info("All rollouts already complete")
        return

    def _run_single_rollout(model: ModelSpec, idx: int, out: Path) -> None:
        logger.info(f"Running rollout {idx} for {model.slug}")
        cmd = [
            "mini-extra",
            "swebench",
            "--subset",
            config.swebench.dataset,
            "--split",
            config.swebench.split,
            "--filter",
            filter_regex,
            "--model",
            model.api_string,
            "-o",
            str(out),
            "-c",
            "swebench.yaml",
            "-c",
            f"agent.step_limit={config.step_limit}",
        ]
        if config.max_workers > 1:
            cmd.extend(["-w", str(config.max_workers)])

        logger.info(f"Command: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        logger.info(f"Rollout {idx} for {model.slug} complete → {out}")

    max_concurrent = config.max_rollout_workers
    if max_concurrent <= 1:
        for model, idx, out in pending:
            _run_single_rollout(model, idx, out)
    else:
        logger.info(f"Running {len(pending)} rollouts with up to {max_concurrent} concurrent subprocesses")
        with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
            futures = {
                pool.submit(_run_single_rollout, model, idx, out): (model.slug, idx) for model, idx, out in pending
            }
            for future in as_completed(futures):
                slug, idx = futures[future]
                future.result()  # propagate exceptions


@beartype
def _parse_eval_reports(
    log_root: Path,
    run_id: str,
    preds_file: Path,
    instance_ids: list[str],
) -> dict[str, bool]:
    """Read per-instance report.json files written by swebench evaluation.

    swebench writes to: {cwd}/logs/run_evaluation/{run_id}/{model_escaped}/{instance_id}/report.json
    """
    preds_data = load_json(preds_file)
    any_pred = next(iter(preds_data.values()))
    model_escaped = any_pred["model_name_or_path"].replace("/", "__")

    results: dict[str, bool] = {}
    for instance_id in instance_ids:
        report_file = log_root / "logs" / "run_evaluation" / run_id / model_escaped / instance_id / "report.json"
        if report_file.exists():
            report = load_json(report_file)
            results[instance_id] = report.get(instance_id, {}).get("resolved", False)
        else:
            logger.warning(f"No evaluation report for {instance_id} (run_id={run_id}), marking as failed")
            results[instance_id] = False
    return results


@beartype
def phase_evaluate(
    config: ExperimentConfig,
    instances: list[InstanceInfo],
) -> dict[str, dict[str, dict[int, bool]]]:
    """Phase: Evaluate rollouts via swebench harness CLI (idempotent).

    Returns {model_slug: {instance_id: {rollout_idx: pass/fail}}}.
    When max_rollout_workers > 1, multiple evaluation subprocesses run concurrently.
    """
    results_out = evaluation_results_path(config.run_dir)

    instance_ids = [inst.instance_id for inst in instances]
    eval_cwd = config.run_dir / "evaluation"
    eval_cwd.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, dict[int, bool]]] = {
        model.slug: {iid: {} for iid in instance_ids} for model in config.agent_models
    }

    if results_out.exists():
        logger.info(f"Loading existing evaluation results from {results_out}")
        raw = load_json(results_out)
        for model_slug, instances_dict in raw.items():
            if model_slug in results:
                for inst, rollouts in instances_dict.items():
                    if inst in results[model_slug]:
                        results[model_slug][inst] = {int(k): v for k, v in rollouts.items()}

    tasks: list[tuple[ModelSpec, int]] = []
    for model in config.agent_models:
        for idx in range(config.n_rollouts):
            # Skip if already evaluated
            if all(idx in results[model.slug][iid] for iid in instance_ids):
                logger.info(f"Skipping completed evaluation: {model.slug} rollout {idx}")
                continue
            preds = preds_path(config.run_dir, model.slug, idx)
            if not preds.exists():
                raise FileNotFoundError(f"Predictions not found at {preds}. Run rollouts first.")
            tasks.append((model, idx))

    if not tasks:
        return results

    def _eval_single(model: ModelSpec, idx: int) -> tuple[str, int, dict[str, bool]]:
        preds = preds_path(config.run_dir, model.slug, idx)
        run_id = f"{model.slug}_r{idx}"
        logger.info(f"Evaluating {model.slug} rollout {idx} (run_id={run_id})")

        cmd = [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            config.swebench.dataset,
            "--split",
            config.swebench.split,
            "--predictions_path",
            str(preds),
            "--run_id",
            run_id,
            "--max_workers",
            str(max(1, config.max_workers)),
        ]
        logger.info(f"Command: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, cwd=str(eval_cwd))

        resolved = _parse_eval_reports(eval_cwd, run_id, preds, instance_ids)
        return model.slug, idx, resolved

    max_concurrent = config.max_rollout_workers
    if max_concurrent <= 1:
        for model, idx in tasks:
            slug, ridx, resolved = _eval_single(model, idx)
            for iid, passed in resolved.items():
                results[slug][iid][ridx] = passed
    else:
        logger.info(f"Running {len(tasks)} evaluations with up to {max_concurrent} concurrent subprocesses")
        with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
            futures = [pool.submit(_eval_single, model, idx) for model, idx in tasks]
            for future in as_completed(futures):
                slug, ridx, resolved = future.result()
                for iid, passed in resolved.items():
                    results[slug][iid][ridx] = passed

    save_json(results_out, results)
    logger.info(f"Evaluation results saved to {results_out}")
    return results


@beartype
def phase_extract_ground_truths(
    config: ExperimentConfig,
    instances: list[InstanceInfo],
    # {model_slug: {instance_id: {rollout_idx: pass/fail}}}
    eval_results: dict[str, dict[str, dict[int, bool]]],
) -> dict[str, list[GroundTruth]]:
    """Phase: Extract ground truths from trajectories (idempotent)."""
    all_gts: dict[str, list[GroundTruth]] = {}

    with Progress(console=console, speed_estimate_period=3600) as progress:
        task = progress.add_task(
            "Extracting ground truths", total=len(config.agent_models) * len(instances) * config.n_rollouts
        )

        for model in config.agent_models:
            model_eval = eval_results[model.slug]
            for instance in instances:
                key = f"{model.slug}/{instance.instance_id}"
                gts: list[GroundTruth] = []
                instance_eval = model_eval[instance.instance_id]

                for idx in range(config.n_rollouts):
                    gt_out = ground_truth_path(config.run_dir, model.slug, instance.instance_id, idx)
                    if gt_out.exists():
                        gts.append(GroundTruth(**load_json(gt_out)))
                        continue

                    traj_path = rollout_path(config.run_dir, model.slug, instance.instance_id, idx)
                    traj = load_json(traj_path)
                    passed = instance_eval[idx]
                    gt = extract_ground_truth(traj, passed, instance, config.step_limit)
                    save_json(gt_out, asdict(gt))
                    gts.append(gt)
                    progress.advance(task)

                all_gts[key] = gts

    return all_gts


@beartype
def phase_elicit_forecasts(
    config: ExperimentConfig,
    instances: list[InstanceInfo],
    descriptions: dict[str, list[CompressedDescription]],
) -> list[ForecastRecord]:
    """Phase: Elicit all forecasts (idempotent)."""
    pairs = [(inst, descriptions[inst.instance_id]) for inst in instances]
    return elicit_all_forecasts(pairs, config)


@beartype
def main() -> None:
    parser = argparse.ArgumentParser(description="Self-forecasting experiment orchestrator")
    parser.add_argument("config", type=Path, help="Path to config.yaml")
    parser.add_argument(
        "--phase",
        choices=["all", "instances", "summaries", "rollouts", "forecasts", "ground_truths", "evaluation"],
        default="all",
        help="Which phase to run (default: all)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print config and exit")
    parser.add_argument(
        "--num-instance-workers",
        type=int,
        default=None,
        metavar="N",
        help="Max concurrent instance workers within each subprocess (overrides config max_workers; default: serial)",
    )
    parser.add_argument(
        "--num-rollout-workers",
        type=int,
        default=None,
        metavar="N",
        help="Max concurrent rollout/eval subprocesses (overrides config max_rollout_workers; default: serial)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.num_instance_workers is not None:
        config.max_workers = args.num_instance_workers
    if args.num_rollout_workers is not None:
        config.max_rollout_workers = args.num_rollout_workers
    _setup_logging(config.run_dir)

    logger.info(f"Run directory: {config.run_dir}")
    logger.info(f"Agent models: {[m.name for m in config.agent_models]}")
    logger.info(f"Forecaster models: {[m.name for m in config.forecaster_models]}")
    logger.info(f"N instances: {config.swebench.n_instances}, N rollouts: {config.n_rollouts}")
    logger.info(f"Max workers (per subprocess): {config.max_workers}")
    logger.info(f"Max concurrent rollout subprocesses: {config.max_rollout_workers}")

    if args.dry_run:
        logger.info("Dry run — exiting")
        return

    phase = args.phase

    # Phase 1: Instance selection (always needed)
    instances = phase_select_instances(config)

    # Phase 2: Compression ladder
    if phase in ("all", "summaries", "forecasts"):
        descriptions = phase_build_summaries(config, instances)
    else:
        descriptions = {}

    # Phase 3: Rollouts
    if phase in ("all", "rollouts"):
        phase_run_rollouts(config, instances)

    # Phase 4: Evaluation
    if phase in ("all", "evaluation", "ground_truths"):
        eval_results = phase_evaluate(config, instances)
    else:
        eval_results = {}

    # Phase 5: Ground truth extraction
    if phase in ("all", "ground_truths"):
        phase_extract_ground_truths(config, instances, eval_results)

    # Phase 6: Forecast elicitation
    if phase in ("all", "forecasts"):
        phase_elicit_forecasts(config, instances, descriptions)

    logger.info("Done!")


if __name__ == "__main__":
    main()
