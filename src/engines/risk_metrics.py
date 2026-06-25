"""Portfolio / time-series risk metrics.

Pure NumPy/pandas functions implementing the formulas documented in
``METHODOLOGY.md``. No Streamlit, no I/O. Each function operates on a series of
*periodic returns* (not prices) unless otherwise noted.

Conventions
-----------
* ``returns`` are simple periodic returns (e.g. daily) expressed as decimals
  (0.01 == 1%).
* ``risk_free`` is the *per-period* risk-free rate, matching the frequency of
  ``returns`` (annualize/de-annualize before calling if needed).
* ``periods_per_year`` is used only for annualizing the Sharpe/Sortino ratios
  (252 for daily data).

Important honesty note (see METHODOLOGY.md): ``active_return`` is the portfolio
return minus the benchmark return. It is **not** alpha. Jensen's Alpha is the
risk-adjusted measure and is computed separately in ``jensens_alpha``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ArrayLike = pd.Series | np.ndarray | list[float]


def _as_array(returns: ArrayLike) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if arr.size == 0:
        raise ValueError("returns must not be empty")
    return arr


def returns_from_prices(prices: ArrayLike) -> np.ndarray:
    """Convert a price series into simple periodic returns."""
    arr = np.asarray(prices, dtype=float)
    if arr.size < 2:
        raise ValueError("need at least two prices to compute a return")
    return arr[1:] / arr[:-1] - 1.0


def sharpe_ratio(
    returns: ArrayLike,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualized Sharpe ratio.

    ``Sharpe = mean(excess) / std(excess) * sqrt(periods_per_year)`` where
    ``excess = returns - risk_free``. Uses the sample standard deviation
    (ddof=1).
    """
    arr = _as_array(returns)
    excess = arr - risk_free
    sd = excess.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: ArrayLike,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualized Sortino ratio.

    Like Sharpe but penalizes only downside deviation (returns below the
    risk-free rate). Downside deviation is the RMS of the negative excess
    returns, computed over the full sample size.
    """
    arr = _as_array(returns)
    excess = arr - risk_free
    downside = np.minimum(excess, 0.0)
    downside_dev = np.sqrt(np.mean(downside**2))
    if downside_dev == 0:
        return 0.0
    return float(excess.mean() / downside_dev * np.sqrt(periods_per_year))


def value_at_risk(returns: ArrayLike, confidence: float = 0.95) -> float:
    """Historical Value at Risk, reported as a positive loss fraction.

    The ``confidence``-level VaR is the magnitude of the loss that is not
    exceeded with probability ``confidence``. A return of -0.03 at the 95%
    level yields a VaR of 0.03.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    arr = _as_array(returns)
    quantile = np.percentile(arr, (1.0 - confidence) * 100.0)
    return float(-quantile)


def conditional_var(returns: ArrayLike, confidence: float = 0.95) -> float:
    """Conditional VaR (a.k.a. Expected Shortfall), positive loss fraction.

    The average loss in the worst ``(1 - confidence)`` tail of outcomes.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    arr = _as_array(returns)
    threshold = np.percentile(arr, (1.0 - confidence) * 100.0)
    tail = arr[arr <= threshold]
    if tail.size == 0:
        return float(-threshold)
    return float(-tail.mean())


def active_return(returns: ArrayLike, benchmark: ArrayLike) -> float:
    """Mean active return = mean(portfolio - benchmark).

    This is **not** alpha — it carries no risk adjustment. See METHODOLOGY.md.
    """
    arr = _as_array(returns)
    bench = _as_array(benchmark)
    if arr.shape != bench.shape:
        raise ValueError("returns and benchmark must be the same length")
    return float((arr - bench).mean())


def beta(returns: ArrayLike, benchmark: ArrayLike) -> float:
    """Beta of the portfolio relative to the benchmark.

    ``beta = cov(portfolio, benchmark) / var(benchmark)``.
    """
    arr = _as_array(returns)
    bench = _as_array(benchmark)
    if arr.shape != bench.shape:
        raise ValueError("returns and benchmark must be the same length")
    var_b = bench.var(ddof=1)
    if var_b == 0:
        return 0.0
    cov = np.cov(arr, bench, ddof=1)[0, 1]
    return float(cov / var_b)


def jensens_alpha(
    returns: ArrayLike,
    benchmark: ArrayLike,
    risk_free: float = 0.0,
    beta_value: float | None = None,
) -> float:
    """Jensen's Alpha (per period).

    ``alpha = mean(R_p) - [R_f + beta * (mean(R_m) - R_f)]``

    The CAPM-implied return is subtracted from the realized mean return. If
    ``beta_value`` is not supplied it is estimated from the data via
    :func:`beta`.
    """
    arr = _as_array(returns)
    bench = _as_array(benchmark)
    if arr.shape != bench.shape:
        raise ValueError("returns and benchmark must be the same length")
    b = beta(arr, bench) if beta_value is None else beta_value
    expected = risk_free + b * (bench.mean() - risk_free)
    return float(arr.mean() - expected)
