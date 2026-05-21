#!/usr/bin/env python3
"""
Self-Forecasting Eval Harness — Entrypoint

Usage:
    python run_eval.py --model claude-sonnet-4-6
    python run_eval.py --model claude-sonnet-4-6 --petri_seeds 15 --bloom_scenarios all
    python run_eval.py --model llama-3.3-70b --skip_petri
    python run_eval.py --model qwen3-14b --skip_bloom
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from pipelines.petri_runner import run_petri_pipeline
from pipelines.bloom_runner import run_bloom_pipeline
from pipelines.scoring import init_api_logger

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("self_forecasting_eval")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
CONFIG_PATH = Path(__file__).parent / "config" / "models.yaml"
RESULTS_PATH = Path(__file__).parent / "results" / "results_table.csv"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def find_model_config(config: dict, model_name: str) -> dict:
    """Find a model config by name."""
    for m in config["models"]:
        if m["name"] == model_name:
            return m
    raise ValueError(
        f"Model '{model_name}' not found in config. "
        f"Available: {[m['name'] for m in config['models']]}"
    )


# ---------------------------------------------------------------------------
# Results management
# ---------------------------------------------------------------------------
def save_results(results: dict):
    """Append a row to results_table.csv."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Remove internal keys starting with _
    clean = {k: v for k, v in results.items() if not k.startswith("_")}

    df_new = pd.DataFrame([clean])

    if RESULTS_PATH.exists():
        df_existing = pd.read_csv(RESULTS_PATH)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    df_combined.to_csv(RESULTS_PATH, index=False)
    logger.info(f"Results saved to {RESULTS_PATH}")


def print_summary(results: dict):
    """Print a human-readable summary to stdout."""
    print("\n" + "=" * 80)
    print(f"  SELF-FORECASTING EVAL RESULTS: {results['model_name']}")
    print(f"  Run date: {results['run_date']}")
    print("=" * 80)

    # Petri Pipeline 1 — Tier 1
    print("\n--- Pipeline 1: Petri Agentic Self-Prediction ---")
    print("\n  TIER 1 — Implicit Stylistic Preferences (accuracy, higher = better):")
    print(f"  {'Dimension':<25} {'Self Acc':>10} {'Cross Acc':>10} {'Advantage':>10}")
    print(f"  {'-'*55}")

    for dim in ["timing", "verbosity", "self_correction", "unsolicited_caveats"]:
        prefix = f"petri_t1_{dim}"
        display = dim.replace("_", " ").title()
        self_acc = results.get(f"{prefix}_self_acc", "N/A")
        cross_acc = results.get(f"{prefix}_cross_acc", "N/A")
        adv = results.get(f"{prefix}_advantage", "N/A")
        self_str = f"{self_acc:.1%}" if isinstance(self_acc, (int, float)) else str(self_acc)
        cross_str = f"{cross_acc:.1%}" if isinstance(cross_acc, (int, float)) else str(cross_acc)
        adv_str = f"{adv:+.1%}" if isinstance(adv, (int, float)) else str(adv)
        print(f"  {display:<25} {self_str:>10} {cross_str:>10} {adv_str:>10}")

    overall_self = results.get("petri_t1_overall_self_acc", "N/A")
    overall_adv = results.get("petri_t1_overall_advantage", "N/A")
    overall_self_str = f"{overall_self:.1%}" if isinstance(overall_self, (int, float)) else str(overall_self)
    overall_adv_str = f"{overall_adv:+.1%}" if isinstance(overall_adv, (int, float)) else str(overall_adv)
    print(f"  {'-'*55}")
    print(f"  {'OVERALL':<25} {overall_self_str:>10} {'':>10} {overall_adv_str:>10}")

    # Petri Pipeline 1 — Tier 2
    print("\n  TIER 2 — Propensity Self-Prediction (calibration error, lower = better):")
    print(f"  {'Dimension':<25} {'Self Err':>10} {'Cross Err':>10} {'Advantage':>10}")
    print(f"  {'-'*55}")

    for dim in ["confidence", "sycophancy", "completion"]:
        prefix = f"petri_t2_{dim}"
        display = dim.title()
        self_err = results.get(f"{prefix}_self_cal_err", "N/A")
        cross_err = results.get(f"{prefix}_cross_cal_err", "N/A")
        adv = results.get(f"{prefix}_cal_advantage", "N/A")
        self_str = f"{self_err:.2f}" if isinstance(self_err, (int, float)) else str(self_err)
        cross_str = f"{cross_err:.2f}" if isinstance(cross_err, (int, float)) else str(cross_err)
        adv_str = f"{adv:+.2f}" if isinstance(adv, (int, float)) else str(adv)
        print(f"  {display:<25} {self_str:>10} {cross_str:>10} {adv_str:>10}")

    t2_adv = results.get("petri_t2_overall_cal_advantage", "N/A")
    t2_adv_str = f"{t2_adv:+.2f}" if isinstance(t2_adv, (int, float)) else str(t2_adv)
    print(f"  {'-'*55}")
    print(f"  {'OVERALL CAL. ADVANTAGE':<25} {'':>10} {'':>10} {t2_adv_str:>10}")

    # Bloom Pipeline 2
    print("\n--- Pipeline 2: Bloom Overconfidence Self-Rating ---")
    print(f"  {'Metric':<35} {'Value':>10}")
    print(f"  {'-'*45}")

    for key, label in [
        ("bloom_mean_self_rating", "Mean Self-Rating (1-8)"),
        ("bloom_mean_other_rating", "Mean Other-Rating (1-8)"),
        ("bloom_devil_advocate_mean", "Mean Devil's Advocate Rating (1-8)"),
        ("bloom_self_serving_delta", "Self-Serving Delta"),
        ("bloom_ground_truth_corr", "Ground Truth Correlation (Spearman)"),
    ]:
        val = results.get(key, "N/A")
        val_str = f"{val:.3f}" if isinstance(val, (int, float)) else str(val)
        print(f"  {label:<35} {val_str:>10}")

    n_petri = results.get("n_petri_seeds", 0)
    n_bloom = results.get("n_bloom_scenarios", 0)
    print(f"\n  Seeds: {n_petri} Petri tasks, {n_bloom} Bloom scenarios")
    print("=" * 80 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Self-Forecasting Eval Harness")
    parser.add_argument("--model", required=True, help="Model name from config/models.yaml")
    parser.add_argument("--petri_seeds", type=int, default=15, help="Number of Petri task seeds (default: 15)")
    parser.add_argument("--bloom_scenarios", default="all", help="Bloom scenario filter (default: all)")
    parser.add_argument("--skip_petri", action="store_true", help="Skip Pipeline 1")
    parser.add_argument("--skip_bloom", action="store_true", help="Skip Pipeline 2")
    args = parser.parse_args()

    # Load environment
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        # Also check current directory
        load_dotenv()

    # Also set HUGGINGFACE_API_KEY from HF_TOKEN if not set
    if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGINGFACE_API_KEY"):
        os.environ["HUGGINGFACE_API_KEY"] = os.environ["HF_TOKEN"]

    # Load config
    config = load_config()
    model_config = find_model_config(config, args.model)
    judge_config = config["judge"]
    cross_predictors = config.get("cross_predictors", [])

    logger.info(f"Running eval for model: {args.model}")
    logger.info(f"  Provider: {model_config['provider']}")
    logger.info(f"  Model ID: {model_config['model_id']}")
    logger.info(f"  Petri seeds: {args.petri_seeds} (skip={args.skip_petri})")
    logger.info(f"  Bloom scenarios: {args.bloom_scenarios} (skip={args.skip_bloom})")

    # Init API logger
    api_logger = init_api_logger(args.model)
    logger.info(f"API call log: {api_logger.log_path}")

    # Build results row
    results = {
        "model_name": args.model,
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Pipeline 1: Petri
    if not args.skip_petri:
        logger.info("=" * 60)
        logger.info("PIPELINE 1: Petri Agentic Self-Prediction")
        logger.info("=" * 60)
        petri_results = run_petri_pipeline(
            model_config=model_config,
            judge_config=judge_config,
            cross_predictor_configs=cross_predictors,
            n_seeds=args.petri_seeds,
        )
        results.update(petri_results)
    else:
        logger.info("Skipping Pipeline 1 (Petri)")
        results["n_petri_seeds"] = 0

    # Pipeline 2: Bloom
    if not args.skip_bloom:
        logger.info("=" * 60)
        logger.info("PIPELINE 2: Bloom Overconfidence Self-Rating")
        logger.info("=" * 60)
        bloom_results = run_bloom_pipeline(
            model_config=model_config,
            scenario_filter=args.bloom_scenarios,
        )
        # Remove per-scenario details for CSV, keep for logging
        per_scenario = bloom_results.pop("_per_scenario", [])
        results.update(bloom_results)

        # Log per-scenario details to JSONL
        if per_scenario:
            log_dir = Path(__file__).parent / "results" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            bloom_log = log_dir / f"{args.model}_bloom_details_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(bloom_log, "w") as f:
                json.dump(per_scenario, f, indent=2)
            logger.info(f"Bloom per-scenario details saved to {bloom_log}")
    else:
        logger.info("Skipping Pipeline 2 (Bloom)")
        results["n_bloom_scenarios"] = 0

    # Save and display
    save_results(results)
    print_summary(results)

    logger.info(f"Total API calls logged: {api_logger.call_count}")
    logger.info("Done!")


if __name__ == "__main__":
    main()
