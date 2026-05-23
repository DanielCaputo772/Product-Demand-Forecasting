# CPG Demand Forecasting Pipeline

A multi-layer demand forecasting pipeline for a consumer packaged goods (CPG) manufacturer with three product lines — **mayonnaise (Brand A), coffee (Brand B), and tea (Brand C)**. The app ingests macro, supply-chain, and digital-signal data, projects each layer forward at brand-relevant lags, and feeds the engineered signals into a per-SKU Prophet forecast.

Built as an interactive Streamlit application with a companion R validation script using ARIMAX.

> **Note on naming:** Product lines are anonymized as Brand A / B / C. The pipeline is brand-agnostic — the methodology applies to any CPG portfolio with similar input-cost and search-intent structure.

---

## Why this exists

S&OP demand planners typically forecast off internal POS / shipment history alone. That misses the leading indicators that actually drive CPG demand:

- **Input-cost shocks** (soybean oil, arabica, eggs) flow through to shelf prices on a 2–4 month lag, suppressing volume
- **Search interest** (Google Trends) leads register velocity by 1–3 months for impulse and habitual categories
- **Macro indicators** (RDPI, food-at-home CPI) shift trade-down behavior between premium and value SKUs

This pipeline operationalizes those signals into a single, reproducible weekly run — feeding them into Prophet as exogenous regressors at calibrated lags.

---

## Architecture — three data layers

| Layer | Sources | Purpose |
|---|---|---|
| **1 — Macro** | BLS CPI-U sub-indices (Food at Home, Non-Alc Bev, Fats & Oils), FRED RDPI / IP09 / Grocery Sales | Captures the consumer-spending backdrop and category-level retail price pressure |
| **2 — Supply Chain** | yfinance — Soybean Oil (ZL=F), Arabica Coffee (KC=F), Robusta (RC=F), eggs (BLS via FRED) | Leading indicator of input-cost pass-through into shelf price 2–4 months ahead |
| **3 — Digital / Search** | Google Trends (Pytrends) — category-level search interest | Leading indicator of purchase intent 1–3 months ahead |

Each layer is fetched independently with retry / backoff and merged on a monthly date index.

---

## Forecasting — Prophet with exogenous regressors

For each (Brand, SKU) pair the app:

1. Loads internal sales history (user-uploaded; never persisted to disk)
2. Joins the three signal layers on the date index
3. Fits a Prophet model with selected signals as `add_regressor()` inputs
4. Holds out the last N months for backtest
5. Projects forward with **lagged** signal values (commodities lead CPI; search leads POS)

The lag structure is configurable per category from the sidebar — calibrated against historical cross-correlation peaks.

---

## Validation — ARIMAX in R (`arimax_validation.R`)

Before adding a signal to the production Prophet model, it's validated in R using:

- **ADF test** for stationarity
- **Granger causality** (does signal X help predict demand Y beyond Y's own lags?)
- **auto.arima with `xreg=`** — compares ARIMAX vs. ARIMA baseline on out-of-sample RMSE / MAPE

Signals that fail Granger or worsen out-of-sample fit are removed from the Prophet input set. This is the "second opinion" check that keeps the Streamlit dashboard from overfitting on decorative correlations.

---

## How to Run

```bash
git clone https://github.com/DanielCaputo772/cpg-demand-forecasting.git
cd cpg-demand-forecasting

python -m venv .venv
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows

pip install -r requirements.txt
streamlit run app.py
```

The app opens at **http://localhost:8501**.

### Optional API keys

The app works without any keys, but you'll get richer data with:

- **BLS registration key** (free, https://data.bls.gov/registrationEngine/) — unlocks 20-year history (vs. 10 unkeyed) and up to 50 series per request
- **FRED API key** (free, https://fred.stlouisfed.org/docs/api/api_key.html) — higher rate limits

Both are entered in the sidebar at runtime. Nothing is persisted to disk.

### Internal data uploads

The "Internal Sales Upload" tab accepts a CSV/Excel of the user's own demand history. All processing happens in the local Streamlit session — **no data ever leaves the user's browser**.

---

## Project structure

```
cpg-demand-forecasting/
├── app.py                    # Streamlit app — entire pipeline + UI (~2,600 lines)
├── arimax_validation.R       # R companion script for signal validation
├── requirements.txt
└── README.md
```

---

## Stack

- **Python**: Streamlit · Pandas · NumPy · Plotly · Prophet (Meta) · Pytrends · yfinance · SciPy · Requests
- **R**: forecast (Hyndman) · dplyr · readr · ggplot2 · lubridate
- **Data**: BLS Public Data API · FRED API · Yahoo Finance · Google Trends

---

## Roadmap

- Move signal validation from R-companion to a Python `statsmodels` pre-flight inside the app
- Replace category-level Google Trends with **share-of-search** competitive index per brand
- Add scenario simulation: "what if soybean oil + 20%?" → projected SKU-level demand impact
