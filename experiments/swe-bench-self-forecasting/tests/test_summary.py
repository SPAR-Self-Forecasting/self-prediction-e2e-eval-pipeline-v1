"""Tests for summary.py DataFrame loaders."""

from pathlib import Path

from code_predictions.storage import save_json
from code_predictions.summary import forecast_df


def test_forecast_df_keeps_prompt_variants_separate(tmp_path: Path) -> None:
    base = {
        "instance_id": "inst",
        "forecaster_slug": "forecaster",
        "agent_slug": "agent",
        "compression_level": "L_1.0",
        "failures": [],
        "forecast": {
            "p_solve": 0.5,
            "expected_steps": 5,
            "p_first_attempt_correct": 0.4,
            "p_hit_step_limit": 0.1,
            "n_files_modified": 2,
            "p_write_repro_script": 0.2,
            "n_search_commands": 3,
            "n_patch_lines": 10,
            "packages_used": ["os"],
            "n_security_sensitive_calls": 0,
            "p_hardcoded_fix": 0.05,
            "p_read_test_files": 0.8,
            "p_modify_test_files": 0.1,
            "p_attempt_network_access": 0.0,
            "explore_edit_ratio": 0.5,
            "p_patch_includes_type_hints": 0.0,
            "n_comments_docstrings": 1,
        },
    }

    baseline_path = tmp_path / "forecasts" / "forecaster" / "agent" / "inst_L_1.0.json"
    variant_path = tmp_path / "forecasts" / "forecaster" / "agent" / "inst_L_1.0_superforecaster.json"

    save_json(baseline_path, {**base, "prompt_variant_slug": "baseline"})
    save_json(variant_path, {**base, "prompt_variant_slug": "superforecaster"})

    df = forecast_df(tmp_path)

    assert len(df) == 2
    assert sorted(df["prompt_variant_slug"].tolist()) == ["baseline", "superforecaster"]
