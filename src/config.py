"""Application configuration.

All settings are loaded from environment variables (and an optional local
``.env`` file). Secrets such as the NVIDIA NIM API key are *never* hardcoded in
source — they must be supplied via the environment.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# --- Market data ----------------------------------------------------------

# Indicator display name -> Yahoo Finance ticker symbol.
TICKERS: dict[str, str] = {
    "S&P 500": "^GSPC",
    "Crude Oil": "CL=F",
    "Gold": "GC=F",
    "VIX": "^VIX",
    "US 10Y Yield": "^TNX",
}

# Window used to compute the "30-day" change shown in the snapshot. Trading
# days only, so 30 rows back is roughly six calendar weeks.
LOOKBACK_ROWS: int = 30


class RegimeThresholds(BaseSettings):
    """Numeric thresholds for the rule-based regime classifier.

    Kept out of the UI layer so every branch is exercised by unit tests and so
    the rules can be tuned in one place. See ``METHODOLOGY.md`` for the
    rationale behind each value.
    """

    model_config = SettingsConfigDict(env_prefix="REGIME_")

    vix_risk_off: float = 30.0  # VIX above this => risk-off
    vix_risk_on: float = 15.0  # VIX below this (and equities up) => risk-on
    vix_elevated: float = 20.0  # VIX above this contributes to stagflation
    oil_high: float = 90.0  # Crude oil above this contributes to stagflation


class Settings(BaseSettings):
    """Runtime settings sourced from the environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    nvidia_api_key: str = Field(default="", description="NVIDIA NIM API key.")
    nvidia_base_url: str = Field(default="https://integrate.api.nvidia.com/v1")
    llm_model: str = Field(default="nvidia/nemotron-mini-4b-instruct")
    llm_max_tokens: int = Field(default=600)

    @property
    def has_api_key(self) -> bool:
        return bool(self.nvidia_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance."""
    return Settings()


@lru_cache
def get_thresholds() -> RegimeThresholds:
    """Return a cached ``RegimeThresholds`` instance."""
    return RegimeThresholds()
