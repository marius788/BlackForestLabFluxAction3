"""Regression checks for checkpoint comparisons and failure diagnostics."""

import sys
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[1] / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from evaluate import summarize
from plot_results import matched_episodes


def test_summary_keeps_failures_but_reports_error_for_successes_only():
    rows = [
        {"seed": 3, "episode": 0, "move": "e2-e4", "success": 1, "failed_checks": "", "target_error_mm": 3.0},
        {"seed": 3, "episode": 1, "move": "e2-e4", "success": 0, "failed_checks": "physics_stable", "target_error_mm": None},
    ]
    for row in rows:
        row["return"] = 0.0
    result = summarize(rows)
    assert result["median_success_error_mm"] == 3
    assert result["failed_checks"] == {"physics_stable": 1}
    assert result["success_mean"] == 0.5
    assert matched_episodes([result, result]) == 2


def test_plot_counts_are_measured_and_mixed_grids_rejected():
    point = {"episodes": 1, "success_per_seed": {"0": 1.0}, "randomize": True}
    assert matched_episodes([point]) == 1
    assert matched_episodes([{**point, "episodes": 250}]) == 250
    for changed in [{"episodes": 50}, {"success_per_seed": {"1": 1.0}}, {"protocol_version": 2}]:
        with pytest.raises(ValueError, match="different"):
            matched_episodes([point, {**point, **changed}])
    with pytest.raises(ValueError, match="No complete"):
        matched_episodes([])
