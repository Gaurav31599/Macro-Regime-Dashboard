"""Rule-based market regime classification.

This module is intentionally pure: ``classify_regime`` takes plain numbers and
returns a ``RegimeResult``. It does not import Streamlit, yfinance, or perform
any I/O, which makes every branch trivially unit-testable.

The thresholds live in :mod:`src.config` (``RegimeThresholds``) rather than as
magic numbers inline.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.config import RegimeThresholds, get_thresholds


class RegimeLabel(str, Enum):
    """Canonical, machine-readable regime labels."""

    RISK_OFF = "risk_off"
    RISK_ON = "risk_on"
    STAGFLATION = "stagflation_risk"
    NEUTRAL = "neutral"


# Human-facing presentation for each label. Kept separate from the enum so the
# classification logic stays free of emoji/UI concerns.
REGIME_DISPLAY: dict[RegimeLabel, tuple[str, str]] = {
    RegimeLabel.RISK_OFF: (
        "🔴 Risk-Off",
        "High volatility. Defensive positioning suggested.",
    ),
    RegimeLabel.RISK_ON: (
        "🟢 Risk-On",
        "Low volatility, equities rising. Growth environment.",
    ),
    RegimeLabel.STAGFLATION: (
        "🟡 Stagflation Risk",
        "High oil + elevated volatility.",
    ),
    RegimeLabel.NEUTRAL: (
        "🟠 Neutral / Transitional",
        "Mixed signals across indicators.",
    ),
}


@dataclass(frozen=True)
class RegimeResult:
    """Outcome of a regime classification."""

    label: RegimeLabel

    @property
    def title(self) -> str:
        return REGIME_DISPLAY[self.label][0]

    @property
    def description(self) -> str:
        return REGIME_DISPLAY[self.label][1]

    @property
    def display(self) -> str:
        title, desc = REGIME_DISPLAY[self.label]
        return f"{title} — {desc}"


def classify_regime(
    vix: float,
    sp_change_pct: float,
    oil: float,
    thresholds: RegimeThresholds | None = None,
) -> RegimeResult:
    """Classify the market regime from macro inputs.

    Args:
        vix: Latest VIX level.
        sp_change_pct: S&P 500 percentage change over the lookback window.
        oil: Latest crude oil price.
        thresholds: Optional override; defaults to the configured thresholds.

    Returns:
        A :class:`RegimeResult`.

    Note:
        Branch order is significant and intentionally preserved from the
        original prototype: a risk-off VIX reading takes precedence over the
        stagflation rule even when oil is high.
    """
    t = thresholds or get_thresholds()

    if vix > t.vix_risk_off:
        return RegimeResult(RegimeLabel.RISK_OFF)
    if vix < t.vix_risk_on and sp_change_pct > 0:
        return RegimeResult(RegimeLabel.RISK_ON)
    if oil > t.oil_high and vix > t.vix_elevated:
        return RegimeResult(RegimeLabel.STAGFLATION)
    return RegimeResult(RegimeLabel.NEUTRAL)
