"""Tests for the market data layer using an injected fake downloader.

No network access. Focus is on resilience: per-ticker empty frames, retry, and
schema validation.
"""

from __future__ import annotations

import pandas as pd
import pytest
from src.data.market_data import download_ticker, fetch_macro_data


def _frame(values: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.DataFrame({"Close": values}, index=idx)


def test_fetch_drops_only_the_empty_ticker() -> None:
    # One ticker returns an empty frame; the others must still come through.
    def downloader(ticker: str, **_: object) -> pd.DataFrame:
        if ticker == "BAD":
            return pd.DataFrame()
        return _frame([1.0, 2.0, 3.0])

    tickers = {"Good A": "AAA", "Bad": "BAD", "Good B": "BBB"}
    df = fetch_macro_data(tickers, downloader=downloader)

    assert list(df.columns) == ["Good A", "Good B"]
    assert not df.empty


def test_fetch_returns_empty_when_all_fail() -> None:
    def downloader(ticker: str, **_: object) -> pd.DataFrame:
        return pd.DataFrame()

    df = fetch_macro_data({"X": "X"}, downloader=downloader)
    assert df.empty


def test_fetch_result_has_datetime_index_and_is_sorted() -> None:
    def downloader(ticker: str, **_: object) -> pd.DataFrame:
        return _frame([3.0, 1.0, 2.0])

    df = fetch_macro_data({"A": "A"}, downloader=downloader)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing


def test_download_ticker_retries_then_succeeds() -> None:
    calls = {"n": 0}

    def downloader(ticker: str, **_: object) -> pd.DataFrame:
        calls["n"] += 1
        if calls["n"] < 2:
            raise ConnectionError("transient")
        return _frame([1.0, 2.0])

    result = download_ticker("A", retries=3, backoff=0.0, downloader=downloader)
    assert result is not None
    assert calls["n"] == 2


def test_download_ticker_gives_up_and_returns_none() -> None:
    def downloader(ticker: str, **_: object) -> pd.DataFrame:
        raise ConnectionError("always fails")

    result = download_ticker("A", retries=2, backoff=0.0, downloader=downloader)
    assert result is None


def test_download_ticker_handles_persistent_empty() -> None:
    def downloader(ticker: str, **_: object) -> pd.DataFrame:
        return pd.DataFrame()

    result = download_ticker("A", retries=2, backoff=0.0, downloader=downloader)
    assert result is None


@pytest.mark.parametrize("bad", [None, pd.DataFrame({"Open": [1, 2]})])
def test_download_ticker_rejects_frames_without_close(bad: object) -> None:
    def downloader(ticker: str, **_: object) -> object:
        return bad

    result = download_ticker("A", retries=1, backoff=0.0, downloader=downloader)
    assert result is None
