"""Streamlit entrypoint for the Macro Regime Dashboard.

This file is deliberately thin: it orchestrates the UI and delegates all
business logic (data fetching, regime classification, LLM brief generation) to
the ``src`` package. Run with::

    streamlit run app/Home.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

# Make the project root importable when run via `streamlit run app/Home.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import LOOKBACK_ROWS, get_settings  # noqa: E402
from src.data.market_data import cached_macro_data  # noqa: E402
from src.engines.regime_classifier import classify_regime  # noqa: E402
from src.llm.macro_brief import (  # noqa: E402
    MacroSnapshot,
    build_client,
    generate_brief,
)

st.set_page_config(
    page_title="Macro Regime Dashboard", layout="wide", page_icon="🌍"
)
st.title("🌍 Macro Regime Dashboard")
st.caption(
    "Decision-support / portfolio-demonstration tool built on free-tier data. "
    "Not investment advice and not investment-grade research."
)


def _pct_change(latest: float, prev: float) -> float:
    return (latest - prev) / prev * 100.0


with st.spinner("Fetching macro data..."):
    df = cached_macro_data()

if df.empty:
    st.error("Could not fetch data. Try again.")
    st.stop()

if len(df) <= LOOKBACK_ROWS:
    st.warning("Not enough history for a 30-day comparison; using earliest row.")
    prev = df.iloc[0]
else:
    prev = df.iloc[-LOOKBACK_ROWS]

latest = df.iloc[-1]

st.subheader("Current Macro Snapshot")
cols = st.columns(len(latest))
for i, (name, val) in enumerate(latest.items()):
    change = _pct_change(val, prev[name])
    cols[i].metric(name, f"{val:.2f}", f"{change:.1f}% (30d)")

st.subheader("6-Month Trends")
for col in df.columns:
    fig = px.line(df, y=col, title=col)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("📊 Market Regime")
vix = float(latest.get("VIX", 20))
sp_change = _pct_change(latest["S&P 500"], prev["S&P 500"])
oil = float(latest.get("Crude Oil", 70))
regime = classify_regime(vix=vix, sp_change_pct=sp_change, oil=oil)
st.info(regime.display)

st.subheader("🤖 AI Macro Brief")
settings = get_settings()
if not settings.has_api_key:
    st.warning(
        "Set NVIDIA_API_KEY in your .env to enable the AI macro brief."
    )
elif st.button("Generate Macro Brief"):
    snapshot = MacroSnapshot(
        sp500=float(latest["S&P 500"]),
        sp_change_pct=sp_change,
        vix=vix,
        gold=float(latest["Gold"]),
        gold_change_pct=_pct_change(latest["Gold"], prev["Gold"]),
        oil=latest.get("Crude Oil", "N/A"),
        yield_10y=latest.get("US 10Y Yield", "N/A"),
        regime=regime.display,
    )
    with st.spinner("Generating brief..."):
        client = build_client(settings)
        st.write(generate_brief(snapshot, client, settings))
