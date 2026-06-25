# Methodology

This document defines exactly what the Macro Regime Dashboard computes and how.
It is meant to match the implemented code line-for-line — if the code and this
document ever disagree, that is a bug in one of them.

> **Scope and honesty.** This is a decision-support / portfolio-demonstration
> tool built on **free-tier, end-of-day data** from Yahoo Finance. It is not
> investment advice, not "alpha-generating," and not investment-grade research.
> No causal claims are made: the regime rules are descriptive heuristics, not
> forecasts.

---

## 1. Data

Source: Yahoo Finance via `yfinance`, daily closes over a 6-month window.

| Indicator | Ticker | Role |
|---|---|---|
| S&P 500 | `^GSPC` | Broad US equity direction |
| Crude Oil | `CL=F` | Energy / inflation pressure |
| Gold | `GC=F` | Safe-haven / inflation hedge |
| VIX | `^VIX` | Implied equity volatility |
| US 10Y Yield | `^TNX` | Rates / growth-inflation outlook |

Each ticker is fetched independently (`src/data/market_data.py`). A ticker that
returns an empty frame is dropped and logged; the remaining indicators are
still returned. Fetches retry with linear backoff before giving up.

The **30-day change** is computed over `LOOKBACK_ROWS = 30` *trading rows*
(`src/config.py`), i.e. `(latest - prev) / prev * 100`. With ~21 trading days
per month this window is roughly six calendar weeks — it is a fixed-row lookback,
not a calendar-month difference.

---

## 2. Regime classification

Implemented as a pure function `classify_regime(vix, sp_change_pct, oil)` in
`src/engines/regime_classifier.py`. Thresholds live in `RegimeThresholds`
(`src/config.py`), not inline.

The branches are evaluated **in this order**, and order matters:

1. **Risk-Off** — `vix > 30`.
2. **Risk-On** — `vix < 15` **and** `sp_change_pct > 0`.
3. **Stagflation Risk** — `oil > 90` **and** `vix > 20`.
4. **Neutral / Transitional** — anything else.

Consequences of the ordering, made explicit:

- A risk-off VIX reading (`> 30`) takes precedence over the stagflation rule
  even when oil is high.
- Inequalities are strict. `vix == 30` is **not** risk-off; `sp_change_pct == 0`
  is **not** risk-on.

These are explainable heuristics for context, not validated signals.

---

## 3. Risk metrics

Implemented in `src/engines/risk_metrics.py`. All functions take *periodic
returns* (decimals, 0.01 == 1%) unless named `_from_prices`. `risk_free` is a
per-period rate matching the return frequency. `periods_per_year` (252 for daily
data) is used only to annualize the Sharpe and Sortino ratios.

### Returns from prices
`r_t = P_t / P_{t-1} - 1` (simple returns).

### Sharpe ratio (annualized)
$$\text{Sharpe} = \frac{\overline{r - r_f}}{\sigma_{r - r_f}} \cdot \sqrt{N}$$

where $\sigma$ is the **sample** standard deviation (ddof = 1) of excess
returns and $N$ = `periods_per_year`. Returns 0 when the excess series has zero
variance.

### Sortino ratio (annualized)
Same numerator as Sharpe, but the denominator is **downside deviation** —
the root-mean-square of the negative excess returns, taken over the full sample
size:
$$\text{DD} = \sqrt{\tfrac{1}{n}\sum_t \min(r_t - r_f,\,0)^2}, \qquad
\text{Sortino} = \frac{\overline{r - r_f}}{\text{DD}} \cdot \sqrt{N}.$$
Returns 0 when there is no downside.

### Value at Risk (historical)
The $c$-confidence VaR is the magnitude of the $(1-c)$ empirical quantile of
returns, reported as a **positive loss fraction**:
$$\text{VaR}_c = -\,Q_{1-c}(r).$$
Quantiles use NumPy's default linear interpolation.

### Conditional VaR / Expected Shortfall
The average loss in the worst $(1-c)$ tail:
$$\text{CVaR}_c = -\,\mathbb{E}\!\left[\,r \mid r \le Q_{1-c}(r)\,\right],$$
also reported as a positive loss fraction.

### Beta
$$\beta = \frac{\operatorname{cov}(r_p, r_m)}{\operatorname{var}(r_m)}$$
(sample covariance/variance, ddof = 1). Returns 0 if benchmark variance is 0.

### Jensen's Alpha (per period)
$$\alpha = \overline{r_p} - \big[\,r_f + \beta\,(\overline{r_m} - r_f)\,\big].$$
$\beta$ is estimated from the data unless supplied. This is the
**risk-adjusted** excess return.

### Active return — *not alpha*
$$\text{Active} = \overline{r_p - r_m}.$$
This is the mean benchmark-relative return. It carries **no risk adjustment**
and is deliberately **not** labelled alpha. Jensen's Alpha (above) is the
risk-adjusted measure; the two are distinct and must not be conflated.

---

## 4. AI macro brief

`src/llm/macro_brief.py` builds a prompt from a `MacroSnapshot` and sends it to
an OpenAI-compatible LLM (NVIDIA NIM by default). The client is injected, so the
prompt construction is fully unit-tested without any network call. The model's
prose is **not** validated by tests — only the prompt and message structure are.

The system prompt instructs the model to address each indicator separately and
explicitly states this is decision-support context on free-tier data, not
personalized investment advice.

---

## 5. Known limitations (MVP)

- End-of-day, free-tier data; no intraday, no survivorship/quality guarantees.
- Regime rules are hand-set heuristics, not backtested or statistically
  validated.
- Risk metrics assume returns are passed at a consistent frequency; the app UI
  currently surfaces the regime and brief, not a full risk report.
- The LLM brief can be wrong or generic; treat it as a drafting aid.
