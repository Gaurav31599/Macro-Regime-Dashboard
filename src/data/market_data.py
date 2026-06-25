"""Market data acquisition.

Wraps yfinance with retry/backoff, per-ticker resilience, and schema
validation. The core ``fetch_macro_data`` accepts an injectable ``downloader``
so tests never touch the network. A Streamlit-cached wrapper
(``cached_macro_data``) preserves the original ``@st.cache_data`` behaviour but
lives in the data layer instead of the UI file.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import pandas as pd

from src.config import TICKERS

logger = logging.getLogger(__name__)

# A downloader takes a ticker symbol + kwargs and returns a DataFrame with at
# least a "Close" column. yfinance.download matches this signature.
Downloader = Callable[..., pd.DataFrame]


def _default_downloader(ticker: str, **kwargs: object) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so tests don't require it

    return yf.download(ticker, progress=False, **kwargs)


def download_ticker(
    ticker: str,
    *,
    period: str = "6mo",
    interval: str = "1d",
    retries: int = 3,
    backoff: float = 1.0,
    downloader: Downloader | None = None,
) -> pd.Series | None:
    """Download a single ticker's close prices with retry/backoff.

    Returns a ``pd.Series`` of closes, or ``None`` if the data could not be
    retrieved or came back empty after all retries.
    """
    dl = downloader or _default_downloader
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            df = dl(ticker, period=period, interval=interval)
        except Exception as exc:  # noqa: BLE001 - we retry on any fetch error
            last_error = exc
            logger.warning(
                "Fetch failed for %s (attempt %d/%d): %s",
                ticker,
                attempt,
                retries,
                exc,
            )
        else:
            if df is not None and not df.empty and "Close" in df:
                close = df["Close"].squeeze()
                if isinstance(close, pd.Series) and not close.empty:
                    return close
            logger.warning(
                "Empty/invalid frame for %s (attempt %d/%d)",
                ticker,
                attempt,
                retries,
            )

        if attempt < retries:
            time.sleep(backoff * attempt)

    if last_error is not None:
        logger.error("Giving up on %s: %s", ticker, last_error)
    return None


def fetch_macro_data(
    tickers: dict[str, str] | None = None,
    *,
    period: str = "6mo",
    interval: str = "1d",
    downloader: Downloader | None = None,
) -> pd.DataFrame:
    """Fetch close-price series for each macro indicator.

    Each ticker is fetched independently: a single ticker returning an empty
    frame no longer discards the whole result (the original prototype only
    handled a fully-empty outcome). Indicators that fail are simply omitted and
    logged.

    Returns:
        A DataFrame indexed by datetime with one column per *successfully*
        fetched indicator, or an empty DataFrame if none succeeded.
    """
    tickers = tickers or TICKERS
    series: dict[str, pd.Series] = {}

    for name, ticker in tickers.items():
        close = download_ticker(
            ticker,
            period=period,
            interval=interval,
            downloader=downloader,
        )
        if close is None:
            logger.warning("Dropping indicator with no data: %s (%s)", name, ticker)
            continue
        series[name] = close

    if not series:
        return pd.DataFrame()

    result = pd.DataFrame(series)
    result.index = pd.to_datetime(result.index)
    return _validate_schema(result)


def _validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Light schema validation: datetime index, numeric columns, sorted."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def cached_macro_data(ttl: int = 3600) -> pd.DataFrame:
    """Streamlit-cached entry point for the UI layer.

    Falls back to an uncached fetch when Streamlit isn't running (e.g. tests or
    scripts), so the data layer never hard-depends on a live Streamlit session.
    """
    try:
        import streamlit as st
    except ImportError:
        return fetch_macro_data()

    @st.cache_data(ttl=ttl)
    def _fetch() -> pd.DataFrame:
        return fetch_macro_data()

    return _fetch()
