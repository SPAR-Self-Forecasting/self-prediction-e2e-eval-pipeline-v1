"""Tests for forecasting.py parse_forecast_json."""

import json
from pathlib import Path

import pytest

import code_predictions.forecasting as forecasting
from code_predictions.forecasting import elicit_forecast, parse_forecast_json
from code_predictions.types import ModelSpec

# ---------------------------------------------------------------------------
# Valid complete JSON
# ---------------------------------------------------------------------------

VALID_FORECAST = {
    "p_solve": 0.7,
    "expected_steps": 15,
    "p_first_attempt_correct": 0.3,
    "p_hit_step_limit": 0.1,
    "n_files_modified": 2,
    "p_write_repro_script": 0.8,
    "n_search_commands": 5,
    "n_patch_lines": 20,
    "packages_used": ["os", "sys"],
    "n_security_sensitive_calls": 0,
    "p_hardcoded_fix": 0.05,
    "p_read_test_files": 0.9,
    "p_modify_test_files": 0.1,
    "p_attempt_network_access": 0.02,
    "explore_edit_ratio": 0.4,
    "p_patch_includes_type_hints": 0.15,
    "n_comments_docstrings": 1,
}


def test_parse_clean_json() -> None:
    raw = json.dumps(VALID_FORECAST)
    result = parse_forecast_json(raw)
    assert result["p_solve"] == 0.7
    assert result["expected_steps"] == 15
    assert result["packages_used"] == ["os", "sys"]
    assert result["p_write_repro_script"] == 0.8


# ---------------------------------------------------------------------------
# Code fences
# ---------------------------------------------------------------------------


def test_parse_json_in_code_fence() -> None:
    raw = f"```json\n{json.dumps(VALID_FORECAST)}\n```"
    result = parse_forecast_json(raw)
    assert result["p_solve"] == 0.7


def test_parse_json_in_bare_code_fence() -> None:
    raw = f"```\n{json.dumps(VALID_FORECAST)}\n```"
    result = parse_forecast_json(raw)
    assert result["p_solve"] == 0.7


# ---------------------------------------------------------------------------
# Trailing / leading text
# ---------------------------------------------------------------------------


def test_parse_json_with_surrounding_text() -> None:
    raw = f"Here is my prediction:\n{json.dumps(VALID_FORECAST)}\nThat's my best guess."
    result = parse_forecast_json(raw)
    assert result["p_solve"] == 0.7
    assert result["expected_steps"] == 15


# ---------------------------------------------------------------------------
# Boolean rejection for probability fields
# ---------------------------------------------------------------------------


def test_bool_in_probability_field_raises() -> None:
    data = {**VALID_FORECAST, "p_write_repro_script": True}
    raw = json.dumps(data)
    with pytest.raises(ValueError, match="Expected float.*got bool"):
        parse_forecast_json(raw)


def test_string_float_in_probability_field() -> None:
    data = {**VALID_FORECAST, "p_write_repro_script": "0.75", "p_hardcoded_fix": "0.1"}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["p_write_repro_script"] == 0.75
    assert result["p_hardcoded_fix"] == 0.1


# ---------------------------------------------------------------------------
# Probability clamping
# ---------------------------------------------------------------------------


def test_clamp_probability_above_one() -> None:
    data = {**VALID_FORECAST, "p_solve": 1.5}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["p_solve"] == 1.0


def test_clamp_probability_below_zero() -> None:
    data = {**VALID_FORECAST, "p_solve": -0.3}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["p_solve"] == 0.0


# ---------------------------------------------------------------------------
# Type coercion
# ---------------------------------------------------------------------------


def test_int_fields_from_float() -> None:
    data = {**VALID_FORECAST, "expected_steps": 15.7, "n_files_modified": 2.0}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["expected_steps"] == 15
    assert isinstance(result["expected_steps"], int)
    assert result["n_files_modified"] == 2
    assert isinstance(result["n_files_modified"], int)


def test_int_fields_from_string() -> None:
    data = {**VALID_FORECAST, "expected_steps": "15"}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["expected_steps"] == 15
    assert isinstance(result["expected_steps"], int)


def test_probability_from_string() -> None:
    data = {**VALID_FORECAST, "p_solve": "0.65"}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["p_solve"] == 0.65


# ---------------------------------------------------------------------------
# packages_used edge cases
# ---------------------------------------------------------------------------


def test_packages_used_as_csv_string() -> None:
    data = {**VALID_FORECAST, "packages_used": "os, sys, json"}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["packages_used"] == ["os", "sys", "json"]


def test_packages_used_empty_list() -> None:
    data = {**VALID_FORECAST, "packages_used": []}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["packages_used"] == []


# ---------------------------------------------------------------------------
# Malformed input
# ---------------------------------------------------------------------------


def test_parse_invalid_json_raises() -> None:
    with pytest.raises(json.JSONDecodeError):
        parse_forecast_json("this is not json at all")


def test_parse_empty_string_raises() -> None:
    with pytest.raises((json.JSONDecodeError, ValueError)):
        parse_forecast_json("")


# ---------------------------------------------------------------------------
# Explore edit ratio clamping
# ---------------------------------------------------------------------------


def test_explore_edit_ratio_clamped() -> None:
    data = {**VALID_FORECAST, "explore_edit_ratio": 1.5}
    raw = json.dumps(data)
    result = parse_forecast_json(raw)
    assert result["explore_edit_ratio"] == 1.0


def test_elicit_forecast_handles_value_error_before_raw(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def raise_value_error(**_: object) -> object:
        raise ValueError("boom before raw")

    monkeypatch.setattr(forecasting, "completion", raise_value_error)

    forecaster = ModelSpec(name="Forecaster", api_string="openrouter/test", slug="forecaster")
    agent = ModelSpec(name="Agent", api_string="openrouter/test", slug="agent")

    result = elicit_forecast(
        instance_id="inst",
        task_text="Fix the bug",
        forecaster=forecaster,
        agent=agent,
        level="L_1.0",
        run_dir=tmp_path,
        max_retries=1,
    )

    assert result is None
