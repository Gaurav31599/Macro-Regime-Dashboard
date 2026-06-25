"""Known-input/known-output tests for the risk metric formulas.

Expected values are derived by hand from the formulas documented in
METHODOLOGY.md (not by re-running the implementation).
"""

from __future__ import annotations

import numpy as np
import pytest
from src.engines import risk_metrics as rm


def test_returns_from_prices() -> None:
    result = rm.returns_from_prices([100.0, 110.0, 99.0])
    np.testing.assert_allclose(result, [0.10, -0.10])


def test_returns_from_prices_needs_two_points() -> None:
    with pytest.raises(ValueError):
        rm.returns_from_prices([100.0])


def test_sharpe_ratio_known_value() -> None:
    # mean=0.05, sample std=sqrt(0.005)=0.0707107, periods_per_year=1.
    result = rm.sharpe_ratio([0.0, 0.10], risk_free=0.0, periods_per_year=1)
    assert result == pytest.approx(0.70710678, rel=1e-6)


def test_sharpe_zero_when_no_variance() -> None:
    assert rm.sharpe_ratio([0.02, 0.02, 0.02]) == 0.0


def test_sortino_ratio_known_value() -> None:
    # mean=0.066667, downside_dev=sqrt(0.01/3)=0.0577350, periods=1.
    result = rm.sortino_ratio(
        [0.10, 0.20, -0.10], risk_free=0.0, periods_per_year=1
    )
    assert result == pytest.approx(1.15470054, rel=1e-6)


def test_sortino_zero_when_no_downside() -> None:
    assert rm.sortino_ratio([0.01, 0.02, 0.03]) == 0.0


def test_value_at_risk_known_value() -> None:
    # 95% VaR of this set is the magnitude of the 5th percentile (-0.09).
    result = rm.value_at_risk(
        [-0.10, -0.05, 0.0, 0.05, 0.10], confidence=0.95
    )
    assert result == pytest.approx(0.09, rel=1e-9)


def test_value_at_risk_rejects_bad_confidence() -> None:
    with pytest.raises(ValueError):
        rm.value_at_risk([0.01, -0.01], confidence=1.5)


def test_conditional_var_known_value() -> None:
    # 60% conf => 40th percentile threshold = -0.02; tail = {-0.10, -0.05};
    # mean = -0.075 => CVaR = 0.075.
    result = rm.conditional_var(
        [-0.10, -0.05, 0.0, 0.05, 0.10], confidence=0.60
    )
    assert result == pytest.approx(0.075, rel=1e-9)


def test_active_return_is_mean_difference() -> None:
    result = rm.active_return([0.02, 0.03], [0.01, 0.01])
    assert result == pytest.approx(0.015)


def test_beta_of_identical_series_is_one() -> None:
    series = [0.01, -0.01, 0.02]
    assert rm.beta(series, series) == pytest.approx(1.0)


def test_beta_of_doubled_series_is_two() -> None:
    bench = [0.01, -0.01, 0.02]
    returns = [2 * x for x in bench]
    assert rm.beta(returns, bench) == pytest.approx(2.0)


def test_jensens_alpha_zero_when_returns_match_benchmark() -> None:
    series = [0.01, -0.01, 0.02]
    assert rm.jensens_alpha(series, series, risk_free=0.0) == pytest.approx(0.0)


def test_jensens_alpha_constant_excess() -> None:
    # returns = benchmark + 0.01 => beta 1, expected = mean_bench,
    # alpha = constant excess = 0.01.
    bench = [0.0, 0.02, 0.04]
    returns = [x + 0.01 for x in bench]
    result = rm.jensens_alpha(returns, bench, risk_free=0.0)
    assert result == pytest.approx(0.01, rel=1e-9)


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        rm.active_return([0.01, 0.02], [0.01])


def test_empty_returns_raise() -> None:
    with pytest.raises(ValueError):
        rm.sharpe_ratio([])
