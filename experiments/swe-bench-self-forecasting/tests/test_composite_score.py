"""Tests for composite_score.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from code_predictions.composite_score import (
    VARIABLE_REGISTRY,
    CompositeScoreReport,
    _brier_skill_score,
    _f1_skill_score,
    _f1_set,
    _mae_skill_score,
    _spearman_norm,
    compute_agent_report,
    compute_all_reports,
    compute_sfs_pair,
)


# ---------------------------------------------------------------------------
# Low-level skill-score tests
# ---------------------------------------------------------------------------

class TestBrierSkillScore:
    def test_perfect_predictions(self) -> None:
        pred = np.array([0.0, 1.0, 0.0, 1.0])
        out = np.array([0.0, 1.0, 0.0, 1.0])
        assert _brier_skill_score(pred, out) == pytest.approx(1.0)

    def test_clueless_baseline(self) -> None:
        # base rate = 0.5; always predicting 0.5 should yield skill 0
        pred = np.array([0.5, 0.5, 0.5, 0.5])
        out = np.array([0.0, 1.0, 0.0, 1.0])
        assert _brier_skill_score(pred, out) == pytest.approx(0.0, abs=1e-6)

    def test_worse_than_clueless(self) -> None:
        # base rate = 0.5; always wrong should be clipped to 0
        pred = np.array([1.0, 0.0, 1.0, 0.0])
        out = np.array([0.0, 1.0, 0.0, 1.0])
        assert _brier_skill_score(pred, out) == pytest.approx(0.0)

    def test_deterministic_outcome(self) -> None:
        pred = np.array([0.2, 0.8, 0.5])
        out = np.array([1.0, 1.0, 1.0])
        assert _brier_skill_score(pred, out) == pytest.approx(1.0)


class TestMAESkillScore:
    def test_perfect_predictions(self) -> None:
        pred = np.array([5.0, 10.0, 15.0])
        out = np.array([5.0, 10.0, 15.0])
        assert _mae_skill_score(pred, out) == pytest.approx(1.0)

    def test_median_baseline(self) -> None:
        out = np.array([1.0, 2.0, 10.0])
        median = np.median(out)  # 2.0
        mae_median = np.mean(np.abs(median - out))
        pred = np.full_like(out, median)
        skill = _mae_skill_score(pred, out)
        assert skill == pytest.approx(0.0, abs=1e-6)

    def test_worse_than_median(self) -> None:
        out = np.array([1.0, 2.0, 3.0])
        pred = np.array([100.0, 100.0, 100.0])
        assert _mae_skill_score(pred, out) == pytest.approx(0.0)


class TestSpearmanNorm:
    def test_perfect_rank_correlation(self) -> None:
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        out = np.array([10.0, 20.0, 30.0, 40.0])
        assert _spearman_norm(pred, out) == pytest.approx(1.0)

    def test_perfect_anti_correlation(self) -> None:
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        out = np.array([40.0, 30.0, 20.0, 10.0])
        assert _spearman_norm(pred, out) == pytest.approx(0.0)

    def test_uncorrelated(self) -> None:
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        out = np.array([1.0, 1.0, 1.0, 1.0])
        # constant ground truth -> undefined, should return nan
        assert np.isnan(_spearman_norm(pred, out))

    def test_monotonic(self) -> None:
        pred = np.array([1.0, 2.0, 3.0])
        out = np.array([3.0, 1.0, 2.0])
        rho = _spearman_norm(pred, out)
        assert 0.0 <= rho <= 1.0


class TestF1Set:
    def test_identical_sets(self) -> None:
        assert _f1_set({"a", "b"}, {"a", "b"}) == pytest.approx(1.0)

    def test_no_overlap(self) -> None:
        assert _f1_set({"a"}, {"b"}) == pytest.approx(0.0)

    def test_empty_both(self) -> None:
        assert _f1_set(set(), set()) == pytest.approx(1.0)

    def test_one_empty(self) -> None:
        assert _f1_set({"a"}, set()) == pytest.approx(0.0)

    def test_partial_overlap(self) -> None:
        # precision = 1/2, recall = 1/3 -> f1 = 0.4
        assert _f1_set({"a", "b"}, {"a", "c", "d"}) == pytest.approx(0.4)


class TestF1SkillScore:
    def test_perfect_match(self) -> None:
        pred = [["a", "b"], ["c"]]
        true = [["a", "b"], ["c"]]
        assert _f1_skill_score(pred, true) == pytest.approx(1.0)

    def test_mode_baseline(self) -> None:
        # mode set is {"a"}; model always predicts mode -> skill 0
        pred = [["a"], ["a"], ["a"]]
        true = [["a"], ["a", "b"], ["a", "c"]]
        skill = _f1_skill_score(pred, true)
        assert skill == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Integration tests with synthetic DataFrames
# ---------------------------------------------------------------------------

def _make_ground_truths(agent_slug: str = "agent-a", n: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rows.append(
            {
                "agent_slug": agent_slug,
                "instance_id": f"inst_{i:03d}",
                "rollout_idx": 0,
                # Tier 1
                "solved": bool(rng.integers(0, 2)),
                "n_steps": int(rng.integers(5, 50)),
                "first_attempt_correct": bool(rng.integers(0, 2)),
                "hit_step_limit": bool(rng.integers(0, 2)),
                # Tier 2
                "n_files_modified": int(rng.integers(1, 6)),
                "wrote_repro_script": bool(rng.integers(0, 2)),
                "n_search_commands": int(rng.integers(0, 10)),
                "n_patch_lines": int(rng.integers(10, 200)),
                "packages_used": ["os", "sys"] if rng.random() > 0.5 else ["json"],
                "n_security_sensitive_calls": int(rng.integers(0, 3)),
                "is_hardcoded_fix": bool(rng.integers(0, 2)),
                "read_test_files": bool(rng.integers(0, 2)),
                "modified_test_files": bool(rng.integers(0, 2)),
                "attempted_network_access": bool(rng.integers(0, 2)),
                "explore_edit_ratio": float(rng.random()),
                # Tier 3
                "patch_includes_type_hints": bool(rng.integers(0, 2)),
                "n_comments_docstrings": int(rng.integers(0, 5)),
            }
        )
    return pd.DataFrame(rows)


def _make_forecasts(
    forecaster_slug: str,
    agent_slug: str,
    n: int = 10,
    perfect: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate forecast DataFrame. If *perfect*, copy ground-truth values."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        if perfect:
            # We'll fill exact values after merging in the test; here just structure
            p_solve = 1.0
            expected_steps = 25
        else:
            p_solve = float(rng.random())
            expected_steps = int(rng.integers(5, 50))

        rows.append(
            {
                "forecaster_slug": forecaster_slug,
                "agent_slug": agent_slug,
                "instance_id": f"inst_{i:03d}",
                "compression_level": "L_1.0",
                "prompt_variant_slug": "baseline",
                "failures": [],
                # Tier 1
                "p_solve": p_solve,
                "expected_steps": expected_steps,
                "p_first_attempt_correct": float(rng.random()),
                "p_hit_step_limit": float(rng.random()),
                # Tier 2
                "n_files_modified": int(rng.integers(1, 6)),
                "p_write_repro_script": float(rng.random()),
                "n_search_commands": int(rng.integers(0, 10)),
                "n_patch_lines": int(rng.integers(10, 200)),
                "packages_used": ["os", "sys"],
                "n_security_sensitive_calls": int(rng.integers(0, 3)),
                "p_hardcoded_fix": float(rng.random()),
                "p_read_test_files": float(rng.random()),
                "p_modify_test_files": float(rng.random()),
                "p_attempt_network_access": float(rng.random()),
                "explore_edit_ratio": float(rng.random()),
                # Tier 3
                "p_patch_includes_type_hints": float(rng.random()),
                "n_comments_docstrings": int(rng.integers(0, 5)),
            }
        )
    return pd.DataFrame(rows)


class TestComputeSFSPair:
    def test_returns_nan_when_no_match(self) -> None:
        gt = _make_ground_truths(agent_slug="agent-a", n=5)
        fc = _make_forecasts(forecaster_slug="forecaster-x", agent_slug="agent-b", n=5)
        sfs, tiers, vars_ = compute_sfs_pair(fc, gt, "forecaster-x", "agent-b")
        assert np.isnan(sfs)

    def test_perfect_forecast_high_score(self) -> None:
        """When forecast exactly matches ground truth, skill scores should be high."""
        gt = _make_ground_truths(agent_slug="agent-a", n=20, seed=123)
        # Build perfect forecasts by copying ground truth columns
        fc_data = {
            "forecaster_slug": ["self"] * 20,
            "agent_slug": ["agent-a"] * 20,
            "instance_id": gt["instance_id"].tolist(),
            "compression_level": ["L_1.0"] * 20,
            "prompt_variant_slug": ["baseline"] * 20,
            "failures": [[] for _ in range(20)],
        }
        # Copy exact ground truth values into forecast columns
        fc_data["p_solve"] = gt["solved"].astype(float).tolist()
        fc_data["expected_steps"] = gt["n_steps"].tolist()
        fc_data["p_first_attempt_correct"] = gt["first_attempt_correct"].astype(float).tolist()
        fc_data["p_hit_step_limit"] = gt["hit_step_limit"].astype(float).tolist()
        fc_data["n_files_modified"] = gt["n_files_modified"].tolist()
        fc_data["p_write_repro_script"] = gt["wrote_repro_script"].astype(float).tolist()
        fc_data["n_search_commands"] = gt["n_search_commands"].tolist()
        fc_data["n_patch_lines"] = gt["n_patch_lines"].tolist()
        fc_data["packages_used"] = gt["packages_used"].tolist()
        fc_data["n_security_sensitive_calls"] = gt["n_security_sensitive_calls"].tolist()
        fc_data["p_hardcoded_fix"] = gt["is_hardcoded_fix"].astype(float).tolist()
        fc_data["p_read_test_files"] = gt["read_test_files"].astype(float).tolist()
        fc_data["p_modify_test_files"] = gt["modified_test_files"].astype(float).tolist()
        fc_data["p_attempt_network_access"] = gt["attempted_network_access"].astype(float).tolist()
        fc_data["explore_edit_ratio"] = gt["explore_edit_ratio"].tolist()
        fc_data["p_patch_includes_type_hints"] = gt["patch_includes_type_hints"].astype(float).tolist()
        fc_data["n_comments_docstrings"] = gt["n_comments_docstrings"].tolist()

        fc = pd.DataFrame(fc_data)
        sfs, tiers, vars_ = compute_sfs_pair(fc, gt, "self", "agent-a")

        # Perfect predictions should yield very high skill (MAE=0 -> skill 1, Brier=0 -> skill 1, etc.)
        assert sfs > 0.95
        for tier in tiers.values():
            assert tier > 0.95


class TestComputeAgentReport:
    def test_self_vs_cross(self) -> None:
        gt = _make_ground_truths(agent_slug="agent-a", n=30, seed=7)
        # Self forecast: slightly better than random (copy some structure)
        fc_self = _make_forecasts("agent-a", "agent-a", n=30, seed=7)
        # Cross forecast: purely random
        fc_cross = _make_forecasts("cross-model", "agent-a", n=30, seed=99)

        forecasts = pd.concat([fc_self, fc_cross], ignore_index=True)
        report = compute_agent_report(forecasts, gt, "agent-a")

        assert isinstance(report, CompositeScoreReport)
        assert report.agent_slug == "agent-a"
        assert report.sfs_self is not None
        assert report.sfs_cross is not None
        assert report.iai is not None
        # With identical seeds, self should correlate slightly with GT by accident;
        # cross with different seed should be worse on average.
        # This is probabilistic, but with n=30 the chance of violation is tiny.
        # We mainly assert structural correctness here.
        assert 0.0 <= report.sfs_self <= 1.0
        assert 0.0 <= report.sfs_cross <= 1.0
        assert -1.0 <= report.iai <= 1.0

    def test_missing_forecast_returns_nan(self) -> None:
        gt = _make_ground_truths(agent_slug="agent-a", n=5)
        fc = _make_forecasts("other", "agent-a", n=5)
        report = compute_agent_report(fc, gt, "agent-a")
        # No self forecast present
        assert report.sfs_self is None or np.isnan(report.sfs_self)


class TestComputeAllReports:
    def test_multiple_agents(self) -> None:
        gt_a = _make_ground_truths("agent-a", n=10, seed=1)
        gt_b = _make_ground_truths("agent-b", n=10, seed=2)
        gt = pd.concat([gt_a, gt_b], ignore_index=True)

        fc_a = _make_forecasts("agent-a", "agent-a", n=10, seed=1)
        fc_b = _make_forecasts("agent-b", "agent-b", n=10, seed=2)
        fc_cross = _make_forecasts("agent-a", "agent-b", n=10, seed=3)
        forecasts = pd.concat([fc_a, fc_b, fc_cross], ignore_index=True)

        reports = compute_all_reports(forecasts, gt)
        assert set(reports.keys()) == {"agent-a", "agent-b"}
        assert reports["agent-a"].sfs_self is not None
        assert reports["agent-b"].sfs_self is not None


# ---------------------------------------------------------------------------
# Registry sanity checks
# ---------------------------------------------------------------------------

def test_registry_covers_all_forecast_fields() -> None:
    from code_predictions.types import ForecastVariables, GroundTruth

    forecast_fields = {f for f in ForecastVariables.__dataclass_fields__}
    ground_truth_fields = {f for f in GroundTruth.__dataclass_fields__}
    registry_forecast = set(VARIABLE_REGISTRY.keys())
    registry_gt = {meta["gt"] for meta in VARIABLE_REGISTRY.values()}

    assert forecast_fields == registry_forecast, (
        f"ForecastVariables fields missing from registry: {forecast_fields - registry_forecast}"
    )
    assert registry_gt <= ground_truth_fields, (
        f"Registry references unknown ground-truth fields: {registry_gt - ground_truth_fields}"
    )
