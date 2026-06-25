"""Unit tests covering every branch of the regime classifier."""

from __future__ import annotations

import pytest
from src.engines.regime_classifier import (
    RegimeLabel,
    classify_regime,
)


def test_risk_off_when_vix_above_threshold() -> None:
    # VIX > 30 dominates regardless of other inputs.
    result = classify_regime(vix=35.0, sp_change_pct=2.0, oil=120.0)
    assert result.label is RegimeLabel.RISK_OFF


def test_risk_off_takes_precedence_over_stagflation() -> None:
    # High oil + high vix would be stagflation, but risk-off is checked first.
    result = classify_regime(vix=40.0, sp_change_pct=-1.0, oil=100.0)
    assert result.label is RegimeLabel.RISK_OFF


def test_risk_on_when_low_vix_and_equities_rising() -> None:
    result = classify_regime(vix=12.0, sp_change_pct=1.5, oil=70.0)
    assert result.label is RegimeLabel.RISK_ON


def test_low_vix_but_equities_falling_is_neutral() -> None:
    # vix < 15 but sp_change not positive => not risk-on.
    result = classify_regime(vix=12.0, sp_change_pct=-0.5, oil=70.0)
    assert result.label is RegimeLabel.NEUTRAL


def test_low_vix_flat_equities_is_neutral() -> None:
    # sp_change == 0 is not > 0, so not risk-on.
    result = classify_regime(vix=12.0, sp_change_pct=0.0, oil=70.0)
    assert result.label is RegimeLabel.NEUTRAL


def test_stagflation_when_high_oil_and_elevated_vix() -> None:
    result = classify_regime(vix=25.0, sp_change_pct=-1.0, oil=95.0)
    assert result.label is RegimeLabel.STAGFLATION


def test_high_oil_but_low_vix_is_neutral() -> None:
    # Oil high but vix not elevated (> 20) => not stagflation.
    result = classify_regime(vix=18.0, sp_change_pct=-1.0, oil=95.0)
    assert result.label is RegimeLabel.NEUTRAL


def test_neutral_when_mixed_signals() -> None:
    result = classify_regime(vix=22.0, sp_change_pct=0.5, oil=70.0)
    assert result.label is RegimeLabel.NEUTRAL


def test_boundary_vix_exactly_30_is_not_risk_off() -> None:
    # Strict inequality: vix == 30 should not be risk-off.
    result = classify_regime(vix=30.0, sp_change_pct=0.5, oil=70.0)
    assert result.label is not RegimeLabel.RISK_OFF


@pytest.mark.parametrize(
    "label",
    [
        RegimeLabel.RISK_OFF,
        RegimeLabel.RISK_ON,
        RegimeLabel.STAGFLATION,
        RegimeLabel.NEUTRAL,
    ],
)
def test_display_strings_present_for_every_label(label: RegimeLabel) -> None:
    from src.engines.regime_classifier import RegimeResult

    result = RegimeResult(label)
    assert result.title
    assert result.description
    assert "—" in result.display
