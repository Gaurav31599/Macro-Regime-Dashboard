# 🌍 Macro Regime Dashboard

A Streamlit dashboard that tracks key macro indicators, classifies the current
market regime with explainable rules, and generates an AI macro brief via an
NVIDIA-hosted (OpenAI-compatible) LLM.

> **What this is.** A decision-support / portfolio-demonstration tool built on
> **free-tier, end-of-day data**. It is **not** investment advice, **not**
> "alpha-generating," and **not** investment-grade research. See
> [`METHODOLOGY.md`](METHODOLOGY.md) for exactly what is computed and its
> limitations.

---

## Architecture

Business logic is fully separated from the UI so every rule and formula is
unit-tested without touching Streamlit or the network.

```
macro-regime-dashboard/
├── app/
│   └── Home.py                 # thin Streamlit entrypoint — no business logic
├── src/
│   ├── config.py               # pydantic settings + regime thresholds (env only)
│   ├── data/
│   │   └── market_data.py       # yfinance wrapper: retry/backoff, per-ticker resilience
│   ├── engines/
│   │   ├── regime_classifier.py # pure fn: (vix, sp_change, oil) -> regime label
│   │   └── risk_metrics.py      # Sharpe/Sortino/VaR/CVaR/Beta/Jensen's Alpha
│   └── llm/
│       └── macro_brief.py       # injectable LLM client + prompt construction
├── tests/                       # pytest: 42 tests, every regime branch + metric
├── .env.example
├── METHODOLOGY.md
├── pyproject.toml               # ruff + pytest + coverage config
└── requirements.txt
```

Key decisions:

- **Regime classification is a pure function.** `classify_regime(...)` takes
  plain numbers, so every branch (risk-on / risk-off / stagflation / neutral)
  is covered by deterministic unit tests.
- **The LLM call is mockable.** The OpenAI-compatible client is injected; tests
  assert prompt construction only and make no network calls.
- **Data fetching is resilient per-ticker.** If one indicator returns an empty
  frame, the rest still load (the original prototype discarded everything).
- **No secrets in source.** The API key is read from the environment / `.env`
  only — never hardcoded.

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # then edit .env with your real NVIDIA NIM key
```

`.env` is gitignored. Get a key from <https://build.nvidia.com/>.

> **Security note.** The original prototype contained a hardcoded NVIDIA NIM API
> key. If you are reusing that key, **revoke it in the NVIDIA NIM dashboard and
> generate a new one** — the replacement belongs in `.env` only.

---

## Run

```bash
streamlit run app/Home.py
```

The dashboard fetches macro data, shows the snapshot + 6-month trends, classifies
the regime, and (if a key is configured) generates an AI macro brief on demand.

---

## Develop

```bash
pytest                          # run the test suite
pytest --cov --cov-report=term-missing   # with coverage
ruff check .                    # lint
```

All tests pass and `ruff check` is clean. Coverage focuses on `src/` — every
regime branch and every risk metric has known-input/known-output tests.

---

## Future improvements

See [`METHODOLOGY.md`](METHODOLOGY.md) §5 for current limitations. Candidate
extensions (not in v1):

- Additional indicators: dollar index (DXY), credit spreads.
- A rule-based regime-history backtest rendered as a timeline.
- A surfaced risk-metrics report using `src/engines/risk_metrics.py`.

These would strengthen the tool but do not change its framing: it remains a
decision-support demo on free-tier data.
