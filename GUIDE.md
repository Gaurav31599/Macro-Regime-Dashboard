# Pipeline Guide: Cleaning, Features, Modelling, Splitting, Model Choice & Statistical Testing

This guide explains the data pipeline behind the Macro Regime Dashboard end to
end. It is deliberately split into **two honest layers**, because conflating
them is the single easiest way to overclaim what this project does.

| Layer | What it is | Status in this repo |
|---|---|---|
| **A. Current pipeline (v1)** | Rule-based classifier + deterministic risk metrics + LLM narrative | ✅ Built & tested |
| **B. Learned-classifier extension** | A supervised ML regime model with train/test splits | 🔭 Design only — *not* built |

> **Read this first.** v1 contains **no trained model**, **no learned
> features**, and therefore **no train/test split**. The regime label comes from
> fixed `if/elif` thresholds (see [`METHODOLOGY.md`](METHODOLOGY.md) §2). Terms
> like "train/test split" and "model choice" only become literal in Layer B.
> Where a section applies only to B, it is marked **(Layer B)**. This keeps the
> project's framing honest: a decision-support demo on free-tier data, not an
> "alpha-generating" or "investment-grade" model.

---

## 0. What the pipeline actually proves today

Be precise about the word "proves." The repo's 42 pytest cases prove
**deterministic correctness**, not statistical performance:

- **Regime classifier** — every branch (risk-on / risk-off / stagflation /
  neutral) plus the boundary cases (`vix == 30`, `sp_change == 0`) is asserted
  against a known label. This proves *the rules are implemented as specified*.
- **Risk metrics** — Sharpe, Sortino, VaR, CVaR, Beta, Jensen's Alpha are each
  checked with hand-derived known-input/known-output values. This proves *the
  formulas match METHODOLOGY.md*.
- **Data layer** — per-ticker resilience, retry, and schema validation are
  asserted with an injected fake downloader. This proves *the fetch logic is
  robust*, with no network calls.

What the tests **do not** prove: that the regime labels are *predictive*, that
the thresholds are *optimal*, or that any of this would make money. Those are
statistical claims (Layer B / §6), and v1 makes none of them.

---

## 1. Data cleaning

**Where:** `src/data/market_data.py`.

| Concern | Handling |
|---|---|
| Missing/empty ticker | Each ticker fetched independently; an empty frame is dropped + logged, the rest still load (the original prototype discarded everything). |
| Transient fetch failure | Retry with linear backoff (`download_ticker`, `retries=3`). |
| Wrong shape / no `Close` | Rejected before entering the frame. |
| Type drift | `_validate_schema` coerces all columns with `pd.to_numeric(errors="coerce")`. |
| Index integrity | Index forced to `DatetimeIndex` and sorted ascending. |

**Not yet handled (and where you'd add it):** explicit NaN gap-filling
(`ffill`/`bfill`) for non-overlapping trading calendars (e.g. oil futures vs
equity holidays), outlier/stale-quote detection, and timezone normalization.
These matter much more in Layer B, where misaligned rows become corrupted
training examples.

---

## 2. Feature engineering

**Current (Layer A):** one derived feature — the **fixed-row lookback percentage
change**, `(latest - prev) / prev * 100` over `LOOKBACK_ROWS = 30` trading rows.
The classifier consumes three scalars at the latest timestamp: `vix`,
`sp_change_pct`, `oil`. That's the entire feature set.

**(Layer B) Candidate features** for a learned classifier, all derivable from
the same 5 series:

- **Returns & momentum** — 1/5/21-day returns per indicator; 50- vs 200-day
  moving-average spreads.
- **Volatility** — rolling realized vol of S&P returns; VIX level *and* VIX
  rate-of-change; VIX term-structure proxy if you add `^VIX3M`.
- **Cross-asset spreads** — real-yield proxy (10Y − inflation proxy),
  gold/oil ratio, stock/bond correlation over a rolling window.
- **Regime persistence** — lagged regime label as a feature (regimes are
  sticky).

**Engineering discipline:** every feature must be computable using **only data
available at time _t_** (no centered windows, no forward-looking normalization).
Standardization stats (mean/std) must be **fit on the training fold only** and
applied to test — fitting a scaler on the full series is leakage.

---

## 3. Data modelling

**Layer A — the model *is* the rule set.** The "model" is a transparent decision
tree written by hand:

```
if vix > 30:                      -> Risk-Off
elif vix < 15 and sp_change > 0:  -> Risk-On
elif oil > 90 and vix > 20:       -> Stagflation Risk
else:                             -> Neutral / Transitional
```

Branch **order is part of the model** (risk-off pre-empts stagflation). It is
fully interpretable and needs no training data — its cost is that the thresholds
are judgement calls, not fitted.

**(Layer B) — supervised classification.** To learn the mapping you need a
**target label**. There is no ground-truth "true regime," so you must define one,
e.g.:

- **Proxy labelling** — forward 21-day S&P return bucketed (up-and-calm =
  risk-on, down-and-volatile = risk-off, …). Honest but circular if you then
  evaluate on returns.
- **Rule-as-teacher** — use the current rules to label history, then learn a
  smoothed version (useful only for noise-reduction, not new signal).
- **Hand-labelled episodes** — analyst-tagged historical regimes (small N,
  highest quality).

The label choice dominates everything downstream — document it explicitly.

---

## 4. Splitting train / test **(Layer B)**

This is the most error-prone step for financial data. **Do not use a random
`train_test_split`** — rows are autocorrelated and a random shuffle leaks future
information into the training fold.

Use **time-ordered, forward-chaining** validation:

```
Fold 1:  train [2018-2020]            -> test [2021]
Fold 2:  train [2018-2021]            -> test [2022]
Fold 3:  train [2018-2022]            -> test [2023]
                ...
Final holdout: most recent period, never touched until the end.
```

Implement with `sklearn.model_selection.TimeSeriesSplit`. Additional rules:

- **Embargo / purge** a gap (e.g. the 21-day label horizon) between train and
  test so a label computed from forward returns can't overlap the test window.
- **No leakage in preprocessing** — fit scalers/encoders inside each training
  fold only.
- **Report per-fold and aggregate** metrics, not a single lucky split.

---

## 5. Model choice **(Layer B)**

Pick the *simplest* model that beats the baselines, and always compare against
two baselines first: **(i) the current rule-based classifier**, and **(ii) a
"persistence" model** that predicts "same regime as yesterday."

| Candidate | Why | Watch-outs |
|---|---|---|
| **Logistic / multinomial regression** | Interpretable coefficients, strong baseline | Linear boundaries only |
| **Gradient-boosted trees (XGBoost/LightGBM)** | Handles non-linear thresholds like the hand rules, gives feature importance | Easy to overfit small macro datasets; needs the embargo + early stopping on a validation fold |
| **Hidden Markov Model** | Models regimes as latent states with sticky transitions — conceptually native to "regimes" | Assumes Gaussian emissions; needs care |
| **Deep nets** | ❌ Not justified | Far too little data; opaque |

Decision rule: if a boosted-tree model doesn't clearly and *consistently* (across
folds) beat the rule-based baseline on the chosen metric, **ship the rules** —
they're free, transparent, and already tested.

---

## 6. Statistical testing

### 6a. What v1 tests (deterministic)
`pytest` proves implementation correctness (see §0). This is necessary but is
**not** statistical evidence of usefulness.

### 6b. What statistical validation requires **(Layer B)**
To make any performance claim, you need formal tests, not just an accuracy
number:

- **Classification quality** — macro-averaged F1 / balanced accuracy (regimes
  are imbalanced); confusion matrix per fold.
- **Significance vs baseline** — McNemar's test comparing the model's
  predictions against the rule-based baseline on the same holdout; a
  **permutation test** (shuffle labels, refit N times) to get a null
  distribution and a p-value for "better than chance."
- **Economic significance** — if you map regimes to a simple allocation, report
  out-of-sample Sharpe and run a **bootstrap / White's Reality Check** to test
  whether the result survives data-snooping correction. (This is also where the
  honesty guardrail bites: Active Return ≠ alpha — see METHODOLOGY.md §3.)
- **Stability** — variance of metrics across folds; a model that only works in
  one window is overfit.

### 6c. The honest verdict
Until 6b is done, the correct claim is: *"the rules are correctly implemented and
the metrics are correctly computed"* — not *"the regimes are predictive."* Stating
more than that would be overclaiming.

---

## 7. End-to-end flow

See the rendered flowchart in the chat. In words:

```
yfinance (5 tickers, 6mo daily)
        ↓  fetch per-ticker + retry/backoff        [src/data/market_data.py]
Clean: drop empties, coerce numeric, sort index
        ↓
Feature: 30-row % change  -> {vix, sp_change, oil} [src/config.py thresholds]
        ↓
Classify regime (pure rules)                       [src/engines/regime_classifier.py]
        ↓                                  ↘
Risk metrics (Sharpe/VaR/…) [risk_metrics.py]   LLM macro brief [src/llm/macro_brief.py]
        ↓                                  ↙
Streamlit UI: snapshot + trends + regime + brief   [app/Home.py]

   ── tested by ──>  pytest (42 cases): every regime branch, every metric, data resilience

   ┄┄ Layer B extension ┄┄> label history -> TimeSeriesSplit (purged) ->
                            train model -> McNemar/permutation vs rule baseline
```
