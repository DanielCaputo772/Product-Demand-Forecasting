#!/usr/bin/env python3
"""
FMCG Consumer Demand Pipeline — Streamlit Interactive App
Categories : Mayonnaise | Coffee | Tea
"""

import json, time, logging, warnings, io
import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import date, datetime
from pathlib import Path
try:
    from scipy import stats
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False

warnings.filterwarnings("ignore")

try:
    from pytrends.request import TrendReq
    PYTRENDS_OK = True
except ImportError:
    PYTRENDS_OK = False

try:
    import yfinance as yf
    YFINANCE_OK = True
except ImportError:
    YFINANCE_OK = False

try:
    from prophet import Prophet
    PROPHET_OK = True
except ImportError:
    PROPHET_OK = False


# ══════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="FMCG Consumer Demand Pipeline",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("FMCG Consumer Demand Pipeline")
st.caption("Categories: **Mayonnaise · Coffee · Tea** | Layers: Macro · Supply Chain · Digital")


# ══════════════════════════════════════════════════════════════════════
# SIDEBAR — CONFIGURATION
# ══════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.header("Configuration")

    st.subheader("Date Range")
    start_date = st.date_input("Start", value=date(2022, 1, 1))
    end_date   = st.date_input("End",   value=date.today())

    st.subheader("API Keys")
    bls_key  = st.text_input("BLS Key",  type="password", placeholder="Unlocks v2: 50 series, 20 yrs")
    fred_key = st.text_input("FRED Key", type="password", placeholder="Optional — keyless CSV works")

    with st.expander("Lag Structure (months)", expanded=False):
        commodity_lag = st.slider("Commodity Futures → CPI",  1, 6,  3, help="Soybean oil / coffee futures lead CPI by 2–4 months")
        search_lag    = st.slider("Search Trends → POS",      1, 4,  2, help="Google Trends leads Nielsen POS by 4–8 weeks")

    st.subheader("Layers to Run")
    run_macro   = st.checkbox("Layer 1 — Macro (BLS + FRED)",          value=True)
    run_supply  = st.checkbox("Layer 2 — Supply Chain (Futures)",       value=True)
    run_digital = st.checkbox("Layer 3 — Digital / Google Trends",      value=True)
    if run_digital:
        trends_csv_upload = st.file_uploader(
            "Use saved Trends CSV (skips Google fetch)",
            type="csv",
            key="trends_csv_upload",
            help="Upload a previously downloaded Layer 3 CSV to use instead of fetching from Google.",
        )
    else:
        trends_csv_upload = None

    st.subheader("Output")
    output_dir = st.text_input("Output Directory", value="./output")

    st.subheader("Forecast Settings")
    lead_time_months = st.slider(
        "Order lead time (months)", 1, 6, 2,
        help="How far ahead you need stock ready. Sets which forecast month drives the order recommendation."
    )
    forecast_horizon_months = st.slider(
        "Forecast horizon (months)", 3, 18, 6,
        help="Total months ahead to forecast demand."
    )
    changepoint_scale = st.slider(
        "Trend flexibility", 0.05, 0.50, 0.30, step=0.05,
        help="Controls how much the trend can bend to follow demand swings. Higher = more flexible. Default 0.30 suits volatile FMCG SKUs."
    )

    with st.expander("Search Trend Keywords", expanded=False):
        st.caption("Terms used in Layer 3 Google Trends fetch. Edit and re-run the pipeline to update.")
        tea_terms_input    = st.text_input("Tea terms (comma-separated)",    value="sweet tea, iced tea, RTD tea, tea bags, hot tea")
        coffee_terms_input = st.text_input("Coffee terms (comma-separated)", value="ground coffee, premium coffee, k cup coffee, cold brew")
        mayo_terms_input   = st.text_input("Mayo terms (comma-separated)",   value="mayonnaise, salad dressing")

    with st.expander("Custom Trends", expanded=False):
        st.caption("Fetched separately — does not require a full pipeline re-run.")
        your_brand         = st.text_input("Your brand name", placeholder="e.g. Hellmann's")
        competitor_brands  = st.text_input("Competitor brands (comma-separated)", placeholder="e.g. Duke's, Best Foods, Sir Kensington's")
        price_sens_terms   = st.text_input("Price sensitivity terms (comma-separated)", value="cheap mayo, cheap coffee, store brand coffee, coffee sale, instant coffee")
        st.caption("⚠️ Wait ~60 seconds after running the pipeline before clicking Fetch Custom Trends.")
    st.divider()
    run_btn          = st.button("Run Pipeline",        type="primary", use_container_width=True)
    fetch_custom_btn = st.button("Fetch Custom Trends", use_container_width=True)
    if st.button("Clear Cache", use_container_width=True, help="Force a full data refresh on the next pipeline run."):
        st.cache_data.clear()
        st.toast("Cache cleared — next run will fetch fresh data.")


# ══════════════════════════════════════════════════════════════════════
# BUILD CONFIG FROM SIDEBAR
# ══════════════════════════════════════════════════════════════════════

CONFIG = {
    "start_date":  str(start_date),
    "end_date":    str(end_date),
    "start_year":  str(start_date.year),
    "end_year":    str(end_date.year),
    "output_dir":  output_dir,
    "api_keys": {
        "bls":  bls_key  or None,
        "fred": fred_key or None,
    },
    "lags": {
        "commodity_months": commodity_lag,
        "search_months":    search_lag,
    },
    "forecast": {
        "lead_time_months": lead_time_months,
        "horizon_months":   forecast_horizon_months,
        "changepoint_scale": changepoint_scale,
    },
}

OUTPUT_DIR = Path(CONFIG["output_dir"])
OUTPUT_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
# LOG CAPTURE — stores messages to display in app
# ══════════════════════════════════════════════════════════════════════

class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(self.format(record))

list_handler = ListHandler()
list_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

log = logging.getLogger("fmcg_pipeline")
log.setLevel(logging.INFO)
log.handlers = [list_handler]  # reset on each Streamlit run


# ══════════════════════════════════════════════════════════════════════
# SERIES REFERENCE TABLES
# ══════════════════════════════════════════════════════════════════════

BLS_SERIES = {
    "cpi_food_at_home":     "CUUR0000SAF11",
    "cpi_nonalcoholic_bev": "CUUR0000SAF112",
    "cpi_fats_and_oils":    "CUUR0000SAF116",
}

FRED_SERIES = {
    "rdpi":          "DSPIC96",
    "ip09":          "IP09",
    "grocery_sales": "MRTSSM4451USS",
}

COMMODITY_TICKERS = {
    "soybean_oil_zl": "ZL=F",
    "coffee_arabica":  "KC=F",
    "coffee_robusta":  "RC=F",
}

# Egg retail price via FRED (BLS avg retail price per dozen)
EGG_FRED_ID = "APU0000708111"

# Metadata for display — units and brand mapping
SUPPLY_META = {
    "soybean_oil_zl": {"label": "Soybean Oil (ZL=F)",      "unit": "USc/lb",     "brand": "Brand A"},
    "coffee_arabica":  {"label": "Arabica Coffee (KC=F)",   "unit": "USc/lb",     "brand": "Brand B"},
    "coffee_robusta":  {"label": "Robusta Coffee (RC=F)",   "unit": "USD/tonne",  "brand": "Brand B"},
    "eggs_dozen_usd":  {"label": "Eggs (retail avg)",       "unit": "USD/dozen",  "brand": "Brand A"},
}

def _parse_terms(raw: str) -> list:
    return [t.strip() for t in raw.split(",") if t.strip()]

TRENDS_TERMS = {
    "tea":    _parse_terms(tea_terms_input),
    "coffee": _parse_terms(coffee_terms_input),
    "mayo":   _parse_terms(mayo_terms_input),
}

BLS_LABELS = {
    "cpi_food_at_home":     "CPI Food at Home",
    "cpi_nonalcoholic_bev": "CPI Non-Alc Beverages",
    "cpi_fats_and_oils":    "CPI Fats & Oils",
}


# ══════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════

def to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    df.index = pd.to_datetime(df.index)
    return df.resample("MS").mean()

def zscore_normalize(df: pd.DataFrame, window: int = 24) -> pd.DataFrame:
    """
    Rolling Z-score: (x - rolling_mean) / rolling_std over `window` months.
    Eliminates look-ahead bias — each month is scored only against its own history.
    std == 0 or NaN produces NaN (handled by replacing 0 with NaN before dividing).
    """
    result = df.copy()
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col]
        roll_mean = s.rolling(window, min_periods=3).mean()
        roll_std  = s.rolling(window, min_periods=3).std().replace(0, np.nan)
        result[col] = (s - roll_mean) / roll_std
    return result

def apply_lag(df: pd.DataFrame, cols: list, lag_months: int) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[f"{col}_lag{lag_months}m"] = df[col].shift(lag_months)
    return df

def safe_get(url: str, timeout: int = 20, **kwargs):
    for attempt in range(2):
        try:
            r = requests.get(url, timeout=timeout, **kwargs)
            r.raise_for_status()
            return r
        except Exception as e:
            log.warning(f"Attempt {attempt+1} failed for {url}: {e}")
            time.sleep(2)
    return None


# ══════════════════════════════════════════════════════════════════════
# LAYER 1 — MACRO
# ══════════════════════════════════════════════════════════════════════

def fetch_bls_cpi() -> pd.DataFrame:
    log.info("Layer 1 | Fetching BLS CPI sub-indices ...")
    api_key  = CONFIG["api_keys"]["bls"]
    endpoint = (
        "https://api.bls.gov/publicAPI/v2/timeseries/data/"
        if api_key else
        "https://api.bls.gov/publicAPI/v1/timeseries/data/"
    )

    year_span = int(CONFIG["end_year"]) - int(CONFIG["start_year"])
    max_years = 20 if api_key else 10
    if year_span > max_years:
        log.warning(
            f"BLS API: date range spans {year_span} years but the "
            f"{'v2 (with key)' if api_key else 'v1 (no key)'} limit is {max_years} years. "
            f"Data before {int(CONFIG['end_year']) - max_years} will be silently truncated. "
            f"{'Shorten the date range or add a BLS key.' if api_key else 'Add a BLS API key to unlock 20-year history.'}"
        )

    payload = {
        "seriesid":  list(BLS_SERIES.values()),
        "startyear": CONFIG["start_year"],
        "endyear":   CONFIG["end_year"],
    }
    if api_key:
        payload["registrationkey"] = api_key

    try:
        r = requests.post(
            endpoint,
            data=json.dumps(payload),
            headers={"Content-type": "application/json"},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        log.error(f"BLS fetch failed: {e}")
        return pd.DataFrame()

    if data.get("status") != "REQUEST_SUCCEEDED":
        log.warning(f"BLS API warning: {data.get('message', 'unknown')}")
        if "Results" not in data:
            log.error("BLS API returned no Results — check API key or date range.")
            return pd.DataFrame()

    rows = []
    series_lookup = {v: k for k, v in BLS_SERIES.items()}
    for series in data.get("Results", {}).get("series", []):
        sid   = series["seriesID"]
        label = series_lookup.get(sid, sid)
        for obs in series.get("data", []):
            period = obs["period"]
            if not period.startswith("M") or period == "M13":
                continue
            month_num = int(period[1:])
            dt = pd.Timestamp(year=int(obs["year"]), month=month_num, day=1)
            try:
                value = float(obs["value"])
            except (ValueError, TypeError):
                continue  # skip "-" or null entries BLS returns for missing months
            rows.append({"date": dt, "series": label, "value": value})

    if not rows:
        log.warning("BLS returned no data rows.")
        return pd.DataFrame()

    df = (
        pd.DataFrame(rows)
        .pivot(index="date", columns="series", values="value")
        .sort_index()
    )
    df.index.name = "date"
    log.info(f"  BLS CPI: {len(df)} months x {len(df.columns)} series")
    return df


def fetch_fred_series() -> pd.DataFrame:
    log.info("Layer 1 | Fetching FRED series (RDPI, IP09, EPU) ...")
    frames = {}
    for name, series_id in FRED_SERIES.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        if CONFIG["api_keys"]["fred"]:
            url += f"&api_key={CONFIG['api_keys']['fred']}"
        r = safe_get(url)
        if r is None:
            log.warning(f"  FRED {series_id} unavailable")
            continue
        try:
            df_s = pd.read_csv(io.StringIO(r.text))
            # FRED changed column name from "DATE" to "observation_date" — handle both
            date_col = next(
                (c for c in df_s.columns if c.lower() in ("date", "observation_date")),
                None,
            )
            if date_col is None:
                log.warning(f"  FRED {series_id}: no date column found, columns={df_s.columns.tolist()}")
                continue
            df_s[date_col] = pd.to_datetime(df_s[date_col])
            df_s = df_s.set_index(date_col)
            df_s.index.name = "date"
            df_s.columns = [name]
            df_s.replace(".", np.nan, inplace=True)
            df_s[name] = pd.to_numeric(df_s[name], errors="coerce")
            frames[name] = df_s
            log.info(f"  FRED {series_id} ({name}): {len(df_s)} observations")
        except Exception as e:
            log.warning(f"  FRED parse error for {series_id}: {e}")

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames.values(), axis=1).sort_index()


def build_macro_layer() -> pd.DataFrame:
    log.info("Building Layer 1: Macro ...")
    cpi  = fetch_bls_cpi()
    fred = fetch_fred_series()
    parts = [df for df in [cpi, fred] if not df.empty]
    if not parts:
        log.error("Layer 1: No macro data retrieved.")
        return pd.DataFrame()
    macro = pd.concat(parts, axis=1)
    macro = to_monthly(macro)
    macro = macro[macro.index >= CONFIG["start_date"]]
    return macro


# ══════════════════════════════════════════════════════════════════════
# LAYER 2 — SUPPLY CHAIN
# ══════════════════════════════════════════════════════════════════════

def fetch_commodity_futures() -> pd.DataFrame:
    if not YFINANCE_OK:
        log.warning("yfinance not installed — skipping commodity futures.")
        return pd.DataFrame()
    log.info("Layer 2 | Fetching commodity futures via yfinance ...")
    frames = {}
    for name, ticker in COMMODITY_TICKERS.items():
        try:
            raw = yf.download(
                ticker,
                start=CONFIG["start_date"],
                end=CONFIG["end_date"],
                interval="1mo",
                progress=False,
                auto_adjust=True,
            )
            if raw.empty:
                log.warning(f"  {ticker} returned empty")
                continue

            # Newer yfinance returns MultiIndex columns like ("Close", "ZL=F") — flatten
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            price_col = "Close" if "Close" in raw.columns else raw.columns[0]
            s = raw[[price_col]].iloc[:, 0].rename(name)

            # Strip timezone if present (futures sometimes return tz-aware index)
            if hasattr(s.index, "tz") and s.index.tz is not None:
                s.index = s.index.tz_localize(None)

            frames[name] = s
            log.info(f"  {ticker} ({name}): {len(s)} months")
        except Exception as e:
            log.warning(f"  {ticker} error: {e}")

    if not frames:
        log.error("Layer 2: all commodity tickers failed — check yfinance install / network.")
        return pd.DataFrame()
    df = pd.concat(frames, axis=1)
    df.index = pd.to_datetime(df.index)
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "date"
    return df




def fetch_egg_prices() -> pd.DataFrame:
    """Fetch BLS average retail egg price (per dozen) via FRED."""
    log.info("Layer 2 | Fetching egg retail prices via FRED ...")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={EGG_FRED_ID}"
    if CONFIG["api_keys"]["fred"]:
        url += f"&api_key={CONFIG['api_keys']['fred']}"
    r = safe_get(url)
    if r is None:
        log.warning("  Egg price series unavailable.")
        return pd.DataFrame()
    try:
        df = pd.read_csv(io.StringIO(r.text))
        date_col = next((c for c in df.columns if c.lower() in ("date", "observation_date")), None)
        if date_col is None:
            log.warning("  Egg price: no date column found.")
            return pd.DataFrame()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
        df.index.name = "date"
        df.columns = ["eggs_dozen_usd"]
        df["eggs_dozen_usd"] = pd.to_numeric(df["eggs_dozen_usd"], errors="coerce")
        df = df[df.index >= CONFIG["start_date"]]
        log.info(f"  Egg prices: {len(df)} months")
        return df
    except Exception as e:
        log.warning(f"  Egg price fetch failed: {e}")
        return pd.DataFrame()


def build_supply_layer() -> pd.DataFrame:
    log.info("Building Layer 2: Supply Chain ...")
    futures = fetch_commodity_futures()
    eggs    = fetch_egg_prices()

    parts = [df for df in [futures, eggs] if not df.empty]
    if not parts:
        log.error("Layer 2: No supply chain data retrieved.")
        return pd.DataFrame()

    supply = pd.concat(parts, axis=1)
    supply = to_monthly(supply)
    supply = supply[supply.index >= CONFIG["start_date"]]
    return supply


# ══════════════════════════════════════════════════════════════════════
# LAYER 3 — DIGITAL / SEARCH
# ══════════════════════════════════════════════════════════════════════

TRENDS_ANCHORS = {
    "tea":    "tea",
    "coffee": "coffee",
    "mayo":   "mayonnaise",
}

def _fetch_single_trend_batch(pt, batch: list) -> pd.DataFrame:
    """Fetch one batch with retry logic. Returns empty DataFrame on failure."""
    for attempt in range(2):
        try:
            pt.build_payload(
                batch,
                cat=0,
                timeframe=f"{CONFIG['start_date']} {CONFIG['end_date']}",
                geo="US",
            )
            df_batch = pt.interest_over_time()
            if df_batch.empty:
                return pd.DataFrame()
            if "isPartial" in df_batch.columns:
                df_batch = df_batch.drop(columns=["isPartial"])
            time.sleep(15)
            return df_batch
        except Exception as e:
            log.warning(f"  Pytrends batch {batch} attempt {attempt+1}: {e}")
            if "429" in str(e) or "rate" in str(e).lower():
                log.warning("  Google rate-limit — waiting 90s before retry")
                time.sleep(90)
            else:
                break
    return pd.DataFrame()


def fetch_google_trends(terms: list, category_label: str, pt=None) -> pd.DataFrame:
    """
    Fetch each term individually anchored against a high-volume reference term
    so all results are on a comparable scale regardless of batch composition.

    Strategy:
      1. Fetch [anchor, term] for each term separately.
      2. Divide term / anchor to get a ratio.
      3. Multiply by 100 so the anchor = 100 baseline.
    This prevents low-volume terms being zeroed out by high-volume batch-mates.
    A shared TrendReq instance (pt) can be passed in to reuse the same session
    across all category fetches and reduce rate-limit exposure.
    """
    if not PYTRENDS_OK:
        log.warning("pytrends not installed — skipping Google Trends.")
        return pd.DataFrame()
    if pt is None:
        try:
            pt = TrendReq(hl="en-US", tz=300)
        except Exception as e:
            log.warning(f"  Pytrends init failed: {e}")
            return pd.DataFrame()

    anchor = TRENDS_ANCHORS.get(category_label, "food")
    anchored = {}

    for term in terms:
        if term == anchor:
            continue
        df_pair = _fetch_single_trend_batch(pt, [anchor, term])
        if df_pair.empty or anchor not in df_pair.columns or term not in df_pair.columns:
            log.warning(f"  Anchored fetch returned no data for '{term}' vs anchor '{anchor}'")
            continue
        anchor_series = df_pair[anchor].replace(0, np.nan)
        ratio = (df_pair[term] / anchor_series * 100).rename(term)
        anchored[term] = ratio
        log.info(f"  Anchored trend '{term}' vs '{anchor}': {ratio.notna().sum()} non-null weeks")

    if not anchored:
        log.error(
            f"Layer 3 [{category_label}]: No anchored trend data. Likely causes: "
            "(1) pytrends not installed — run: pip install pytrends  "
            "(2) Google rate-limit — wait a few minutes and retry  "
            "(3) Network/proxy blocking requests to trends.google.com"
        )
        return pd.DataFrame()

    df = pd.concat(anchored.values(), axis=1)
    df.index.name = "date"
    import re
    df.columns = [f"trends_{category_label}_{re.sub(r'[^A-Za-z0-9_]', '_', c)}" for c in df.columns]
    log.info(f"  Google Trends [{category_label}]: {len(df)} weeks x {len(df.columns)} terms (anchored)")
    return df


def build_digital_layer() -> pd.DataFrame:
    log.info("Building Layer 3: Digital / Search Trends ...")
    if not PYTRENDS_OK:
        log.error("Layer 3: pytrends not installed — run: pip install pytrends")
        return pd.DataFrame()
    try:
        pt = TrendReq(hl="en-US", tz=300)
        log.info("  Pytrends: single shared session created for all category fetches.")
    except Exception as e:
        log.error(f"  Pytrends init failed: {e}")
        return pd.DataFrame()
    frames = []
    for category, terms in TRENDS_TERMS.items():
        if not terms:
            log.warning(f"  Layer 3: no terms configured for '{category}' — skipping.")
            continue
        df_cat = fetch_google_trends(terms, category, pt=pt)
        if not df_cat.empty:
            frames.append(df_cat)
    if not frames:
        log.error("Layer 3: Google Trends returned no data. Check rate limits or network.")
        return pd.DataFrame()
    digital = pd.concat(frames, axis=1)
    digital = to_monthly(digital)
    digital = digital[digital.index >= CONFIG["start_date"]]
    return digital




# ══════════════════════════════════════════════════════════════════════
# PROCESSING — Normalise + Lag + Merge
# ══════════════════════════════════════════════════════════════════════

def process_and_merge(macro, supply, digital) -> pd.DataFrame:
    log.info("Processing: Applying lags + Z-score normalisation ...")
    lags = CONFIG["lags"]

    if not supply.empty:
        # Apply lag to futures only — egg retail price is concurrent, not forward-looking
        commodity_cols = [c for c in supply.columns if any(
            x in c for x in ["soybean_oil", "coffee_arabica", "coffee_robusta"]
        )]
        supply = apply_lag(supply, commodity_cols, lags["commodity_months"])

    if not digital.empty:
        digital = apply_lag(digital, list(digital.columns), lags["search_months"])

    def add_z(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        z = zscore_normalize(df[numeric_cols])
        z.columns = [f"{c}_z" for c in z.columns]
        return pd.concat([df, z], axis=1)

    macro   = add_z(macro)
    supply  = add_z(supply)
    digital = add_z(digital)

    merged = None
    for name, df in [("macro", macro), ("supply", supply), ("digital", digital)]:
        if df.empty:
            log.warning(f"  {name} layer is empty — skipping in merge.")
            continue
        merged = df if merged is None else merged.join(df, how="outer", rsuffix=f"_{name}")

    if merged is None:
        log.error("No layers to merge.")
        return pd.DataFrame()

    merged = merged.ffill(limit=2)
    merged.index.name = "date"
    return merged.sort_index()


# ══════════════════════════════════════════════════════════════════════
# PROPHET DEMAND FORECAST
# ══════════════════════════════════════════════════════════════════════

def run_prophet_forecast(sales_df: pd.DataFrame, target_col: str, horizon_months: int,
                         regressors_df: pd.DataFrame = None) -> dict:
    """
    Fit a Prophet model on internal sales data and forecast forward.
    Stockout-flagged periods are excluded from training so the model
    does not learn artificially suppressed demand.
    Returns a result dict with keys: forecast, training_df, horizon_months — or error.
    """
    if not PROPHET_OK:
        return {"error": "Prophet not installed. Run: pip install prophet"}

    raw_df = pd.DataFrame({
        "ds":           sales_df.index,
        "y":            pd.to_numeric(sales_df[target_col], errors="coerce").values,
        "stockout_flag": sales_df["stockout_flag"].values if "stockout_flag" in sales_df.columns else False,
    }).dropna(subset=["y"])

    # Aggregate multiple rows per month to a single row (sum demand, any stockout = flag whole month)
    raw_df = raw_df.groupby("ds", as_index=False).agg(
        y=("y", "sum"),
        stockout_flag=("stockout_flag", "any")
    )

    # Exclude stockout periods from training
    n_excluded = int(raw_df["stockout_flag"].sum())
    prophet_df = raw_df[~raw_df["stockout_flag"]][["ds", "y"]].copy()
    if n_excluded > 0:
        log.info(f"  Forecast: excluded {n_excluded} stockout period(s) from training.")

    if len(prophet_df) < 6:
        return {
            "error": (
                f"Need at least 6 months of clean (non-stockout) data to forecast. "
                f"Currently have {len(prophet_df)} usable month(s). "
                "Extend your date range or resolve stockout gaps."
            )
        }

    def _build_model(reg_cols):
        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            uncertainty_samples=500,
            interval_width=0.80,
            changepoint_prior_scale=CONFIG["forecast"]["changepoint_scale"],
        )
        for c in reg_cols:
            m.add_regressor(c)
        return m

    try:
        # Merge regressors if provided
        reg_cols = []
        if regressors_df is not None and not regressors_df.empty:
            prophet_df = prophet_df.merge(regressors_df, on="ds", how="left")
            reg_cols   = [c for c in regressors_df.columns if c != "ds"]
            for c in reg_cols:
                prophet_df[c] = prophet_df[c].fillna(prophet_df[c].median())

        # Ensure chronological order after any merges
        prophet_df = prophet_df.sort_values("ds").reset_index(drop=True)

        # ── Full-data fit for actual forecast ─────────────────────────
        model = _build_model(reg_cols)
        model.fit(prophet_df)
        future = model.make_future_dataframe(periods=horizon_months, freq="MS")

        if reg_cols:
            last_known = prophet_df[reg_cols].iloc[-1]
            future = future.merge(regressors_df, on="ds", how="left")
            for c in reg_cols:
                future[c] = future[c].fillna(last_known[c])

        forecast = model.predict(future)
        return {
            "forecast":       forecast,
            "training_df":    prophet_df,
            "horizon_months": horizon_months,
            "model":          model,
            "reg_cols":       reg_cols,
        }
    except Exception as e:
        return {"error": f"Prophet fitting failed: {e}"}


# ══════════════════════════════════════════════════════════════════════
# EXPORT HELPER
# ══════════════════════════════════════════════════════════════════════

def download_btn(df: pd.DataFrame, filename: str, label: str):
    st.download_button(
        label=label,
        data=df.to_csv().encode(),
        file_name=filename,
        mime="text/csv",
    )




# ══════════════════════════════════════════════════════════════════════
# CACHED LAYER FETCHERS
# ══════════════════════════════════════════════════════════════════════
# Each wrapper passes the config values that affect the result as
# explicit arguments — st.cache_data uses these as the cache key, so
# changing the date range or API keys automatically invalidates the cache.
# TTL = 24 hours (data sources publish at most daily/weekly/monthly).

@st.cache_data(ttl=86400, show_spinner=False)
def _cached_macro(start_date: str, end_date: str, bls_key, fred_key) -> pd.DataFrame:
    return build_macro_layer()

@st.cache_data(ttl=86400, show_spinner=False)
def _cached_supply(start_date: str, end_date: str) -> pd.DataFrame:
    return build_supply_layer()

@st.cache_data(ttl=86400, show_spinner=False)
def _cached_digital(start_date: str, end_date: str,
                    tea_terms: tuple, coffee_terms: tuple, mayo_terms: tuple) -> pd.DataFrame:
    return build_digital_layer()


# ══════════════════════════════════════════════════════════════════════
# PIPELINE RUNNER
# ══════════════════════════════════════════════════════════════════════

def run_pipeline():
    results = {}
    progress = st.progress(0, text="Starting pipeline...")

    _sd  = CONFIG["start_date"]
    _ed  = CONFIG["end_date"]
    _bls = CONFIG["api_keys"]["bls"]
    _fr  = CONFIG["api_keys"]["fred"]
    _tea = tuple(TRENDS_TERMS["tea"])
    _cof = tuple(TRENDS_TERMS["coffee"])
    _may = tuple(TRENDS_TERMS["mayo"])

    if run_macro:
        progress.progress(10, text="Layer 1: Fetching BLS CPI + FRED macro data...")
        results["macro"] = _cached_macro(_sd, _ed, _bls, _fr)
    else:
        results["macro"] = pd.DataFrame()

    if run_supply:
        progress.progress(35, text="Layer 2: Fetching commodity futures + ingredient prices...")
        results["supply"] = _cached_supply(_sd, _ed)
    else:
        results["supply"] = pd.DataFrame()

    if run_digital:
        _uploaded = st.session_state.get("trends_csv_upload")
        if _uploaded is not None:
            progress.progress(60, text="Layer 3: Loading Trends data from uploaded CSV...")
            try:
                _uploaded.seek(0)
                _trends_from_csv = pd.read_csv(_uploaded, index_col=0, parse_dates=True)
                _trends_from_csv.index = _trends_from_csv.index.to_period("M").to_timestamp()
                results["digital"] = _trends_from_csv
                log.info("Layer 3: loaded from uploaded CSV — Google fetch skipped.")
            except Exception as e:
                log.error(f"Layer 3: failed to load uploaded CSV ({e}) — falling back to Google fetch.")
                results["digital"] = _cached_digital(_sd, _ed, _tea, _cof, _may)
        else:
            progress.progress(60, text="Layer 3: Fetching Google Trends (cached after first run)...")
            results["digital"] = _cached_digital(_sd, _ed, _tea, _cof, _may)
    else:
        results["digital"] = pd.DataFrame()

    progress.progress(90, text="Merging and normalising all layers...")
    try:
        results["merged"] = process_and_merge(
            results["macro"], results["supply"], results["digital"]
        )
    except Exception as e:
        log.error(f"Merge step failed: {e}")
        results["merged"] = pd.DataFrame()

    progress.progress(100, text="Pipeline complete.")
    results["log"] = list_handler.records.copy()
    return results


# ══════════════════════════════════════════════════════════════════════
# CUSTOM TRENDS FETCH
# ══════════════════════════════════════════════════════════════════════

def fetch_custom_trends_data(brand: str, competitors: list, price_terms: list) -> dict:
    """
    Fetch Google Trends for brand, competitor, and price-sensitivity terms.
    Uses the same anchored approach as fetch_google_trends: each term is fetched
    paired with a reference anchor so low-volume terms aren't zeroed out.
    - Competitive: anchor = brand name (if provided), else first competitor
    - Price sensitivity: anchor = 'grocery prices' as a stable reference
    """
    out = {"brand": pd.DataFrame(), "competitive": pd.DataFrame(), "price_sensitivity": pd.DataFrame()}

    if not PYTRENDS_OK:
        st.warning("pytrends not installed — cannot fetch custom trends.")
        return out

    def _fetch_anchored(pt, terms: list, anchor: str, label: str) -> pd.DataFrame:
        """Fetch each term anchored against a reference using a shared TrendReq instance."""
        if not terms or not anchor:
            return pd.DataFrame()
        try:
            anchored = {}
            for term in terms:
                if term == anchor:
                    continue
                df_pair = _fetch_single_trend_batch(pt, [anchor, term])
                if df_pair.empty or anchor not in df_pair.columns or term not in df_pair.columns:
                    log.warning(f"  Custom trends: no data for '{term}' vs anchor '{anchor}'")
                    continue
                anchor_s = df_pair[anchor].replace(0, np.nan)
                ratio = (df_pair[term] / anchor_s * 100).rename(term)
                anchored[term] = ratio
            if not anchored:
                st.warning(
                    f"Custom trends ({label}): no data returned. "
                    "If you just ran the pipeline, wait 60 seconds before clicking "
                    "**Fetch Custom Trends** — Google rate-limits rapid repeated requests."
                )
                return pd.DataFrame()
            df = pd.concat(anchored.values(), axis=1)
            df = to_monthly(df)
            df = df[df.index >= CONFIG["start_date"]]
            return df
        except Exception as e:
            st.warning(f"Custom trends fetch ({label}) failed: {e}")
            return pd.DataFrame()

    ran_competitive = False
    all_brand_terms = ([brand] + competitors) if (brand or competitors) else []
    if all_brand_terms:
        clean_terms = [t.strip() for t in all_brand_terms if t.strip()]
        comp_anchor = brand.strip() if brand.strip() else clean_terms[0]
        try:
            pt = TrendReq(hl="en-US", tz=300)
            df_anchor = _fetch_single_trend_batch(pt, [comp_anchor])
            time.sleep(10)
            anchored_comp = _fetch_anchored(pt, clean_terms, comp_anchor, "competitive")
            if not df_anchor.empty and comp_anchor in df_anchor.columns:
                anchor_monthly = to_monthly(df_anchor[[comp_anchor]])
                anchor_monthly = anchor_monthly[anchor_monthly.index >= CONFIG["start_date"]]
                out["competitive"] = pd.concat([anchor_monthly, anchored_comp], axis=1) if not anchored_comp.empty else anchor_monthly
            else:
                out["competitive"] = anchored_comp
            ran_competitive = True
        except Exception as e:
            st.warning(f"Competitive trends fetch failed: {e}")

    if price_terms:
        clean_price = [t.strip() for t in price_terms if t.strip()]
        if ran_competitive:
            time.sleep(10)  # pause only if competitive fetch just ran
        try:
            pt_ps = TrendReq(hl="en-US", tz=300)
            out["price_sensitivity"] = _fetch_anchored(pt_ps, clean_price, "grocery prices", "price_sensitivity")
        except Exception as e:
            st.warning(f"Price sensitivity fetch failed: {e}")

    return out


# ══════════════════════════════════════════════════════════════════════
# SESSION STATE — run pipeline on button click
# ══════════════════════════════════════════════════════════════════════

if "results" not in st.session_state:
    st.session_state.results = None
if "custom_trends" not in st.session_state:
    st.session_state.custom_trends = None
if "internal_df" not in st.session_state:
    st.session_state.internal_df = None
if "forecast_result" not in st.session_state:
    st.session_state.forecast_result = None
if "forecast_ylabel" not in st.session_state:
    st.session_state.forecast_ylabel = "Forecast"
if "eval_metrics" not in st.session_state:
    st.session_state.eval_metrics = None

if run_btn:
    st.session_state.results = run_pipeline()

if fetch_custom_btn:
    competitors_list = [c.strip() for c in competitor_brands.split(",") if c.strip()]
    price_list       = [t.strip() for t in price_sens_terms.split(",")  if t.strip()]
    with st.spinner("Fetching custom Google Trends..."):
        st.session_state.custom_trends = fetch_custom_trends_data(your_brand.strip(), competitors_list, price_list)
    st.toast("Custom trends fetched.")

results       = st.session_state.results
custom_trends = st.session_state.custom_trends


# ══════════════════════════════════════════════════════════════════════
# TABS — display results
# ══════════════════════════════════════════════════════════════════════

tab_overview, tab_macro, tab_supply, tab_digital, tab_merged, tab_company, tab_forecast, tab_advanced = st.tabs([
    "Overview", "Layer 1 — Macro", "Layer 2 — Supply Chain",
    "Layer 3 — Digital", "Merged Dataset", "Company Analysis",
    "Demand Forecast", "Advanced"
])

# ── OVERVIEW ─────────────────────────────────────────────────────────
with tab_overview:
    st.subheader("Pipeline Overview")

    col1, col2, col3 = st.columns(3)
    if results:
        m, s, d = results["macro"], results["supply"], results["digital"]
        col1.metric("Layer 1 — Macro",   f"{len(m.columns)} cols" if not m.empty else "No data",
                    f"{len(m)} months" if not m.empty else "")
        col2.metric("Layer 2 — Supply",  f"{len(s.columns)} cols" if not s.empty else "No data",
                    f"{len(s)} months" if not s.empty else "")
        col3.metric("Layer 3 — Digital", f"{len(d.columns)} cols" if not d.empty else "No data",
                    f"{len(d)} months" if not d.empty else "")
    else:
        col1.metric("Layer 1 — Macro",   "—")
        col2.metric("Layer 2 — Supply",  "—")
        col3.metric("Layer 3 — Digital", "—")

    st.divider()
    st.markdown("""
| Layer | Sources | Status |
|---|---|---|
| **1 — Macro** | BLS CPI-U sub-indices (Food at Home, Non-Alc Bev, Fats & Oils), FRED RDPI / IP09 / Grocery Sales | Live API |
| **2 — Supply Chain** | yfinance (Soybean Oil ZL=F, Arabica KC=F futures) | Live API |
| **3 — Digital / Search** | Google Trends via Pytrends (Brand C Tea, Brand B Coffee, Brand A Mayonnaise terms) | Live API |

**Lag structure (current sidebar settings — re-run pipeline to apply changes):**
- Commodity futures lead CPI by **{commodity_lag} months**
- Search trends lead POS velocity by **{search_lag} months**
    """.format(**{
        "commodity_lag": commodity_lag,
        "search_lag": search_lag,
    }))

    if not results:
        st.info("Configure the pipeline in the sidebar and click **Run Pipeline** to begin.")


# ── LAYER 1 — MACRO ──────────────────────────────────────────────────
with tab_macro:
    st.subheader("Layer 1 — Macro Indicators")
    if not results or results["macro"].empty:
        st.warning("No macro data. Run the pipeline with Layer 1 enabled.")
    else:
        macro = results["macro"]
        download_btn(macro, "layer_1_macro.csv", "Download Layer 1 CSV")

        cpi_cols = [c for c in macro.columns if c.startswith("cpi") and not c.endswith("_z")]

        # Toggle: index value vs YoY %
        view_mode = st.radio("View mode", ["Index Value (1982–84 = 100)", "Year-over-Year % Change"], horizontal=True)

        if cpi_cols:
            st.markdown("#### CPI Sub-Indices")
            fig = go.Figure()
            for col in cpi_cols:
                if view_mode.startswith("Year"):
                    series = macro[col].pct_change(12) * 100  # 12-month % change
                    yaxis_label = "YoY % Change"
                else:
                    series = macro[col]
                    yaxis_label = "Index Value (1982–84 = 100)"
                fig.add_trace(go.Scatter(
                    x=macro.index, y=series,
                    name=BLS_LABELS.get(col, col), mode="lines"
                ))
            if view_mode.startswith("Year"):
                fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.update_layout(xaxis_title="Date", yaxis_title=yaxis_label,
                              legend=dict(orientation="h", y=-0.3), height=400)
            st.plotly_chart(fig, use_container_width=True)
            if view_mode.startswith("Year"):
                st.caption("YoY % Change = ((this month − same month last year) / same month last year) × 100. Base period (1982–84 = 100) is irrelevant here — only the rate of change is shown.")

        # FRED series charts
        fred_cols = [c for c in macro.columns if c in ("rdpi", "ip09", "grocery_sales")]
        fred_labels = {
            "rdpi":          "Real Disposable Personal Income (RDPI)",
            "ip09":          "Import Price Index: Coffee, Tea & Spices (IP09)",
            "grocery_sales": "Food & Beverage Store Sales — MRTS (grocery_sales)",
        }
        fred_grid = [fred_cols[i:i+2] for i in range(0, len(fred_cols), 2)]
        for row_cols in fred_grid:
            grid = st.columns(len(row_cols))
            for grid_col, col in zip(grid, row_cols):
                with grid_col:
                    st.markdown(f"**{fred_labels.get(col, col)}**")
                    if view_mode.startswith("Year") and col in ("rdpi", "ip09", "grocery_sales"):
                        series = macro[col].pct_change(12) * 100
                        yaxis_label = "YoY %"
                    else:
                        series = macro[col]
                        yaxis_label = col.upper()
                    fig = px.line(x=macro.index, y=series)
                    fig.update_layout(xaxis_title="", yaxis_title=yaxis_label, height=250, margin=dict(t=10))
                    if view_mode.startswith("Year") and col in ("rdpi", "ip09", "grocery_sales"):
                        fig.add_hline(y=0, line_dash="dash", line_color="gray")
                    st.plotly_chart(fig, use_container_width=True)
        if view_mode.startswith("Year"):
            st.caption("YoY % shown for RDPI, IP09, and Grocery Sales.")

        st.markdown("#### Raw Data")
        raw_display = macro[cpi_cols + fred_cols].copy() if (cpi_cols + fred_cols) else macro.copy()
        if view_mode.startswith("Year"):
            yoy = raw_display.pct_change(12) * 100
            yoy.columns = [f"{c}_yoy_pct" for c in yoy.columns]
            st.dataframe(pd.concat([raw_display, yoy], axis=1).tail(24), use_container_width=True)
        else:
            st.dataframe(raw_display.tail(24), use_container_width=True)


# ── LAYER 2 — SUPPLY CHAIN ───────────────────────────────────────────
with tab_supply:
    st.subheader("Layer 2 — Supply Chain")
    if not results or results["supply"].empty:
        st.warning("No supply chain data. Run the pipeline with Layer 2 enabled.")
    else:
        supply = results["supply"]
        download_btn(supply, "layer_2_supply.csv", "Download Layer 2 CSV")

        # Futures prices
        raw_supply = supply[[c for c in supply.columns if not c.endswith("_z") and "lag" not in c]]

        def _supply_summary_row(col: str, s: pd.Series) -> dict:
            """Build a summary dict for a single supply signal."""
            meta    = SUPPLY_META.get(col, {"label": col, "unit": "", "brand": ""})
            current = s.dropna().iloc[-1]  if not s.dropna().empty else np.nan
            yoy     = s.pct_change(12).dropna().iloc[-1] * 100 if len(s.dropna()) > 12 else np.nan
            hi52    = s.last("52W").max()
            lo52    = s.last("52W").min()
            return {
                "Ingredient":    meta["label"],
                "Brand":         meta["brand"],
                "Current":       f"{current:.2f}" if not np.isnan(current) else "—",
                "Unit":          meta["unit"],
                "YoY %":         f"{yoy:+.1f}%" if not np.isnan(yoy) else "—",
                "52W High":      f"{hi52:.2f}"  if not np.isnan(hi52) else "—",
                "52W Low":       f"{lo52:.2f}"  if not np.isnan(lo52) else "—",
            }

        # ── Summary table ─────────────────────────────────────────────
        st.markdown("#### Input Cost Snapshot")
        summary_rows = [_supply_summary_row(c, raw_supply[c]) for c in raw_supply.columns if c in SUPPLY_META]
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
            st.caption("52-week range and YoY % calculated from available history within your selected date range.")

        st.divider()

        # ── Brand A Mayonnaise Inputs ────────────────────────────────────
        mayo_cols = [c for c in raw_supply.columns if c in ("soybean_oil_zl", "eggs_dozen_usd")]
        if mayo_cols:
            st.markdown("#### Brand A — Mayo Input Costs")
            col_a, col_b = st.columns(2)

            with col_a:
                if "soybean_oil_zl" in raw_supply.columns:
                    st.markdown("**Soybean Oil (ZL=F) — USc/lb**")
                    fig_so = go.Figure()
                    fig_so.add_trace(go.Scatter(
                        x=raw_supply.index, y=raw_supply["soybean_oil_zl"],
                        mode="lines", line=dict(color="#e07b39"), name="Soybean Oil"
                    ))
                    fig_so.update_layout(xaxis_title="Date", yaxis_title="USc/lb", height=280, margin=dict(t=10))
                    st.plotly_chart(fig_so, use_container_width=True)

            with col_b:
                if "eggs_dozen_usd" in raw_supply.columns:
                    st.markdown("**Eggs — USD/dozen**")
                    fig_eg = go.Figure()
                    fig_eg.add_trace(go.Scatter(
                        x=raw_supply.index, y=raw_supply["eggs_dozen_usd"],
                        mode="lines", line=dict(color="#f5c842"), name="Eggs"
                    ))
                    fig_eg.update_layout(xaxis_title="Date", yaxis_title="USD/dozen", height=280, margin=dict(t=10))
                    st.plotly_chart(fig_eg, use_container_width=True)

            # YoY % combined — normalises units for cross-ingredient comparison
            st.markdown("**Mayo Inputs — YoY % Change**")
            st.caption("YoY % puts both inputs on a comparable scale despite different price units.")
            fig_mayo_yoy = go.Figure()
            colors = {"soybean_oil_zl": "#e07b39", "eggs_dozen_usd": "#f5c842"}
            for col in mayo_cols:
                s = raw_supply[col].pct_change(12) * 100
                label = SUPPLY_META.get(col, {}).get("label", col)
                fig_mayo_yoy.add_trace(go.Scatter(x=s.index, y=s, name=label, mode="lines",
                                                   line=dict(color=colors.get(col, None))))
            fig_mayo_yoy.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_mayo_yoy.update_layout(xaxis_title="Date", yaxis_title="YoY %",
                                       legend=dict(orientation="h", y=-0.3), height=300)
            st.plotly_chart(fig_mayo_yoy, use_container_width=True)

        st.divider()

        # ── Brand B Coffee Inputs ─────────────────────────────────────────
        coffee_cols = [c for c in raw_supply.columns if c in ("coffee_arabica", "coffee_robusta")]
        if coffee_cols:
            st.markdown("#### Brand B — Coffee Input Costs")
            st.caption("Arabica in USc/lb · Robusta in USD/tonne — different units, shown on separate axes.")

            col_a, col_b = st.columns(2)
            with col_a:
                if "coffee_arabica" in raw_supply.columns:
                    st.markdown("**Arabica (KC=F) — USc/lb**")
                    fig_ar = go.Figure()
                    fig_ar.add_trace(go.Scatter(
                        x=raw_supply.index, y=raw_supply["coffee_arabica"],
                        mode="lines", line=dict(color="#4e3b2b"), name="Arabica"
                    ))
                    fig_ar.update_layout(xaxis_title="Date", yaxis_title="USc/lb", height=280, margin=dict(t=10))
                    st.plotly_chart(fig_ar, use_container_width=True)

            with col_b:
                if "coffee_robusta" in raw_supply.columns:
                    st.markdown("**Robusta (RC=F) — USD/tonne**")
                    fig_ro = go.Figure()
                    fig_ro.add_trace(go.Scatter(
                        x=raw_supply.index, y=raw_supply["coffee_robusta"],
                        mode="lines", line=dict(color="#8b5e3c"), name="Robusta"
                    ))
                    fig_ro.update_layout(xaxis_title="Date", yaxis_title="USD/tonne", height=280, margin=dict(t=10))
                    st.plotly_chart(fig_ro, use_container_width=True)

            # YoY % combined
            st.markdown("**Coffee Inputs — YoY % Change**")
            st.caption("YoY % normalises Arabica (USc/lb) and Robusta (USD/tonne) for direct comparison.")
            fig_cof_yoy = go.Figure()
            coffee_colors = {"coffee_arabica": "#4e3b2b", "coffee_robusta": "#8b5e3c"}
            for col in coffee_cols:
                s = raw_supply[col].pct_change(12) * 100
                label = SUPPLY_META.get(col, {}).get("label", col)
                fig_cof_yoy.add_trace(go.Scatter(x=s.index, y=s, name=label, mode="lines",
                                                  line=dict(color=coffee_colors.get(col, None))))
            fig_cof_yoy.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_cof_yoy.update_layout(xaxis_title="Date", yaxis_title="YoY %",
                                      legend=dict(orientation="h", y=-0.3), height=300)
            st.plotly_chart(fig_cof_yoy, use_container_width=True)

        st.divider()
        st.markdown("#### Raw Data (last 24 months)")
        st.dataframe(raw_supply.tail(24), use_container_width=True)


# ── LAYER 3 — DIGITAL ────────────────────────────────────────────────
with tab_digital:
    st.subheader("Layer 3 — Digital / Search Trends")
    if not results or results["digital"].empty:
        st.warning("No digital data. Run the pipeline with Layer 3 enabled.")
    else:
        digital = results["digital"]
        _src = "Uploaded CSV" if st.session_state.get("trends_csv_upload") else "Google Trends (live fetch)"
        st.caption(f"Layer 3 source: **{_src}**")
        raw_digital_export = digital[[c for c in digital.columns if not c.endswith("_z") and "lag" not in c]]
        download_btn(raw_digital_export, "layer_3_trends.csv", "Download Trends CSV")

        for category in ["tea", "coffee", "mayo"]:
            cat_cols = [c for c in digital.columns
                        if f"trends_{category}_" in c and not c.endswith("_z") and "lag" not in c]
            if cat_cols:
                st.markdown(f"#### {category.title()} — Google Trends (US, monthly avg, anchored)")
                fig = go.Figure()
                for col in cat_cols:
                    term = col.replace(f"trends_{category}_", "").replace("_", " ")
                    fig.add_trace(go.Scatter(x=digital.index, y=digital[col],
                                            name=term, mode="lines"))
                fig.update_layout(
                    xaxis_title="Date",
                    yaxis_title=f"Interest relative to '{TRENDS_ANCHORS.get(category, category)}' anchor (anchor = 100)",
                    height=300,
                    legend=dict(orientation="h", y=-0.4),
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    f"Values are anchored against '{TRENDS_ANCHORS.get(category, category)}' — each term is fetched as a pair "
                    f"with the anchor and expressed as a ratio × 100. A value of 50 means half the search volume of the anchor. "
                    "This allows low-volume terms to show meaningful signal without being zeroed out by high-volume batch-mates."
                )

        st.markdown("#### Raw Data (last 12 months)")
        raw_digital = digital[[c for c in digital.columns if not c.endswith("_z") and "lag" not in c]]
        st.dataframe(raw_digital.tail(12), use_container_width=True)




# ── MERGED DATASET ───────────────────────────────────────────────────
with tab_merged:
    st.subheader("Merged Demand Index")
    if not results or results["merged"].empty:
        st.warning("No merged data available. Run the pipeline first.")
    else:
        merged = results["merged"]
        download_btn(merged, "merged_demand_index.csv", "Download Merged CSV")

        raw_cols = [c for c in merged.columns if not c.endswith("_z") and "lag" not in c]
        z_cols   = [c for c in merged.columns if c.endswith("_z") and "lag" not in c]

        total_cols = len(raw_cols)
        live_cols  = merged[raw_cols].dropna(axis=1, how="all").shape[1]
        st.info(f"{total_cols} signals | {live_cols} with live data | {len(merged)} monthly observations")

        # ── View toggle ───────────────────────────────────────────────
        merged_view = st.radio(
            "Chart view",
            ["YoY % Change (business view)", "Normalized Z-score (cross-layer comparison)"],
            horizontal=True,
            key="merged_view_toggle",
        )

        if merged_view.startswith("Normalized"):
            # Z-score overlay — necessary when comparing signals with different units
            if z_cols:
                st.markdown("#### Normalised Signals — All Layers (Z-score)")
                st.caption("All signals scaled to the same axis so cross-layer patterns are visible. Z-score = how many standard deviations above/below the rolling 24-month average.")
                fig = go.Figure()
                for col in z_cols:
                    series = merged[col].dropna()
                    fig.add_trace(go.Scatter(
                        x=series.index, y=series,
                        name=col.replace("_z", ""), mode="lines", opacity=0.8
                    ))
                fig.add_hline(y=0, line_dash="dash", line_color="gray")
                fig.add_hline(y=2,  line_dash="dot", line_color="red",   opacity=0.4, annotation_text="+2σ")
                fig.add_hline(y=-2, line_dash="dot", line_color="blue",  opacity=0.4, annotation_text="−2σ")
                fig.update_layout(
                    xaxis_title="Date", yaxis_title="Z-Score",
                    legend=dict(orientation="h", y=-0.4), height=450
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            # YoY % view — each layer group shown separately in native terms
            st.markdown("#### YoY % Change by Layer")
            st.caption("Each group shown on its own scale in natural units. Search trends shown as raw index (already 0–100 relative scale).")

            macro_raw = [c for c in raw_cols if c in ("cpi_food_at_home", "cpi_nonalcoholic_bev", "cpi_fats_and_oils", "rdpi", "ip09", "grocery_sales")]
            supply_raw = [c for c in raw_cols if c in ("soybean_oil_zl", "coffee_arabica")]
            digital_raw = [c for c in raw_cols if c.startswith("trends_")]

            if macro_raw:
                st.markdown("**Layer 1 — Macro (YoY % Change)**")
                fig_m = go.Figure()
                for col in macro_raw:
                    s = merged[col].pct_change(12) * 100
                    fig_m.add_trace(go.Scatter(x=s.index, y=s, name=BLS_LABELS.get(col, col), mode="lines"))
                fig_m.add_hline(y=0, line_dash="dash", line_color="gray")
                fig_m.update_layout(xaxis_title="Date", yaxis_title="YoY %",
                                    legend=dict(orientation="h", y=-0.3), height=350)
                st.plotly_chart(fig_m, use_container_width=True)

            if supply_raw:
                st.markdown("**Layer 2 — Supply Chain Inputs (YoY % Change)**")
                st.caption("Futures and egg retail price shown as YoY % to normalise across different price units.")
                fig_s = go.Figure()
                for col in supply_raw:
                    s = merged[col].pct_change(12) * 100
                    label = SUPPLY_META.get(col, {}).get("label", col)
                    fig_s.add_trace(go.Scatter(x=s.index, y=s, name=label, mode="lines"))
                fig_s.add_hline(y=0, line_dash="dash", line_color="gray")
                fig_s.update_layout(xaxis_title="Date", yaxis_title="YoY %",
                                    legend=dict(orientation="h", y=-0.3), height=300)
                st.plotly_chart(fig_s, use_container_width=True)

            if digital_raw:
                st.markdown("**Layer 3 — Search Trends (Raw Index, anchored)**")
                st.caption("Already a relative 0–100 scale — YoY % would be misleading for search indices. Shown as raw anchored values.")
                fig_d = go.Figure()
                for col in digital_raw:
                    label = col.replace("trends_tea_", "").replace("trends_coffee_", "").replace("trends_mayo_", "").replace("_", " ")
                    fig_d.add_trace(go.Scatter(x=merged.index, y=merged[col], name=label, mode="lines"))
                fig_d.update_layout(xaxis_title="Date", yaxis_title="Search Interest (anchored)",
                                    legend=dict(orientation="h", y=-0.3), height=350)
                st.plotly_chart(fig_d, use_container_width=True)

        # Correlation heatmap — raw signals only (no lagged cols, no _z suffix cols)
        heatmap_cols = [
            c for c in merged.columns
            if c.endswith("_z") and "lag" not in c
        ]
        if len(heatmap_cols) >= 2:
            st.markdown("#### Correlation Matrix (Z-Score Signals, Lagged Columns Excluded)")
            heatmap_detrend = st.checkbox(
                "First-difference before correlating (removes shared trends)",
                value=False,
                key="heatmap_detrend",
                help=(
                    "Applies a 1-month difference to every series before computing correlations. "
                    "Reduces spurious correlation between two series that both trend upward over time."
                ),
            )
            heatmap_data = merged[heatmap_cols].dropna(axis=1, how="all")
            if heatmap_detrend:
                heatmap_data = heatmap_data.diff().dropna()
            corr_df = heatmap_data.corr()
            clean_labels = [c.replace("_z", "") for c in corr_df.columns]
            corr_df.columns = clean_labels
            corr_df.index   = clean_labels
            fig_corr = px.imshow(
                corr_df,
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                aspect="auto",
                height=500,
            )
            fig_corr.update_layout(margin=dict(l=0, r=0))
            st.plotly_chart(fig_corr, use_container_width=True)
            st.caption(
                "Lagged columns excluded — correlating a series against its own lag inflates the matrix. "
                + ("First-differenced." if heatmap_detrend else "Enable detrending above if you see unexpectedly high correlations between unrelated signals.")
            )

        # Signal alert system
        st.markdown("#### Signal Alerts")
        st.caption("Flags any signal currently reading above +2σ or below −2σ — statistically unusual levels that warrant attention.")

        ALERT_EXPLANATIONS = {
            "cpi_fats_and_oils":    ("Brand A shelf prices",    "fats & oils CPI elevated — Brand A shelf price pressure building"),
            "cpi_nonalcoholic_bev": ("Brand B / Brand C shelf prices","retail beverage prices at unusual level — monitor consumer trade-down risk"),
            "cpi_food_at_home":     ("grocery inflation",          "broad food-at-home inflation elevated — affects all three brands"),
            "rdpi":                 ("consumer income",            "real disposable income at unusual level — demand driver for premium SKUs"),
            "soybean_oil_zl":       ("Brand A — soybean oil",   "futures elevated — Brand A COGS likely to follow in 2–4 months"),
            "coffee_arabica":       ("Brand B — arabica coffee",       "futures elevated — Brand B ground/K-cup costs likely to follow in 2–4 months"),
            "coffee_robusta":       ("Brand B — robusta coffee",       "futures elevated — affects Brand B blend cost alongside arabica"),
            "eggs_dozen_usd":       ("Brand A — eggs",          "egg retail prices at unusual level — direct mayo input cost impact"),
            "grocery_sales":        ("grocery channel",            "total food & beverage store revenue at unusual level — check category trends"),
        }

        alert_rows = []
        latest = merged.iloc[-1]
        latest_date = merged.index[-1].strftime("%b %Y")
        for col in heatmap_cols:
            base = col.replace("_z", "")
            val  = latest.get(col, np.nan)
            if pd.isna(val):
                continue
            if abs(val) >= 2.0:
                direction = "HIGH" if val > 0 else "LOW"
                category, implication = ALERT_EXPLANATIONS.get(base, (base, "check source data for context"))
                alert_rows.append({
                    "Signal":      base,
                    "Category":    category,
                    "Z-Score":     round(val, 2),
                    "Direction":   direction,
                    "Implication": implication,
                    "As of":       latest_date,
                })

        if alert_rows:
            alert_df = pd.DataFrame(alert_rows).sort_values("Z-Score", key=abs, ascending=False)
            for _, row in alert_df.iterrows():
                icon = "🔴" if row["Direction"] == "HIGH" else "🔵"
                st.warning(
                    f"{icon} **{row['Signal']}** is {row['Direction']} "
                    f"(z = {row['Z-Score']:+.2f}) as of {row['As of']} — "
                    f"*{row['Category']}*: {row['Implication']}"
                )
        else:
            st.success(f"No signals outside ±2σ as of {latest_date}. All indicators within normal range.")

        st.markdown("#### Raw Data — All Signals (last 12 months)")
        st.dataframe(merged[raw_cols].tail(12), use_container_width=True)


# ── COMPANY ANALYSIS ─────────────────────────────────────────────────
with tab_company:
    st.subheader("Company Analysis")
    st.caption("Upload your private quantity/sales data to compare against pipeline signals on a common index scale.")

    # ── Helpers ───────────────────────────────────────────────────────
    def rebase_series(s: pd.Series, base_date: pd.Timestamp) -> pd.Series:
        """Rebase a series so that base_date = 100."""
        s = s.dropna()
        if s.empty:
            return s
        # Find closest available date
        idx = s.index.get_indexer([base_date], method="nearest")[0]
        base_val = s.iloc[idx]
        if base_val == 0 or pd.isna(base_val):
            st.warning(f"Rebase failed: base period value is {base_val} — cannot divide by zero or NaN. Chart not shown.")
            return pd.Series(dtype=float)
        return (s / base_val) * 100

    def share_of_search(df: pd.DataFrame, cols: list) -> pd.DataFrame:
        """Normalise columns within each row so they sum to 100%."""
        subset = df[cols].copy()
        row_totals = subset.sum(axis=1).replace(0, np.nan)
        return subset.div(row_totals, axis=0) * 100

    def lead_lag_corr(x: pd.Series, y: pd.Series, max_lag: int = 12, detrend: bool = False):
        """
        Cross-correlation at each lag with p-values.
        Positive lag = X leads Y by that many months.
        detrend=True: first-differences both series before correlating to remove
        spurious correlation from shared long-run trends.
        Returns (corr_series, pval_series, n_series).
        """
        if detrend:
            x = x.diff().dropna()
            y = y.diff().dropna()
        lags, corrs, pvals, ns = [], [], [], []
        for lag in range(0, max_lag + 1):
            x_lagged = x.shift(lag)
            combined = pd.concat([x_lagged, y], axis=1).dropna()
            n = len(combined)
            if n >= 5 and SCIPY_OK:
                r, p = stats.pearsonr(combined.iloc[:, 0], combined.iloc[:, 1])
            elif n >= 5:
                r = combined.iloc[:, 0].corr(combined.iloc[:, 1])
                p = np.nan  # p-value unavailable without scipy
            else:
                r, p = np.nan, np.nan
            corrs.append(r)
            pvals.append(p)
            ns.append(n)
            lags.append(lag)
        return (
            pd.Series(corrs, index=lags),
            pd.Series(pvals, index=lags),
            pd.Series(ns,    index=lags),
        )

    # ── 1. Upload private data ─────────────────────────────────────────
    st.markdown("### 1. Upload Company Data")
    st.markdown(
        "CSV must have a **date column** (monthly, any common format) "
        "and one or more numeric columns (e.g. `quantity`, `revenue`, `units_sold`)."
    )
    uploaded = st.file_uploader("Upload company CSV", type="csv")

    company_df = pd.DataFrame()
    if uploaded:
        try:
            try:
                raw_co = pd.read_csv(uploaded)
            except UnicodeDecodeError:
                uploaded.seek(0)
                raw_co = pd.read_csv(uploaded, encoding="latin-1")
            date_col = st.selectbox("Select the date column", raw_co.columns.tolist())

            # Let user optionally pick a category/SKU column for filtering before numeric drop
            cat_candidates = ["— none —"] + [c for c in raw_co.columns if c != date_col and raw_co[c].dtype == object]
            cat_col_sel = st.selectbox("Product / SKU filter column (optional)", cat_candidates, key="co_cat_col")
            cat_col = cat_col_sel if cat_col_sel != "— none —" else None

            raw_co[date_col] = pd.to_datetime(raw_co[date_col])
            raw_co = raw_co.set_index(date_col).sort_index()
            raw_co.index = raw_co.index.to_period("M").to_timestamp()

            # Preserve category column alongside numerics
            if cat_col and cat_col in raw_co.columns:
                cat_series = raw_co[cat_col].copy()
                numeric_co = raw_co.select_dtypes(include=[np.number])
                numeric_co.insert(0, cat_col, cat_series)
            else:
                cat_series = None
                numeric_co = raw_co.select_dtypes(include=[np.number])

            if numeric_co.index.duplicated().any() and cat_col is None:
                numeric_co = numeric_co.groupby(level=0).sum()

            if numeric_co.empty or len(numeric_co.select_dtypes(include=[np.number]).columns) == 0:
                st.error("No numeric columns found after parsing. Ensure your CSV has at least one numeric column besides the date.")
            else:
                company_df = numeric_co
                st.success(f"Loaded {len(company_df)} rows × {len(numeric_co.select_dtypes(include=[np.number]).columns)} numeric columns.")
            st.dataframe(company_df.head(5), use_container_width=True)
        except Exception as e:
            st.error(f"Could not parse file: {e}")

    st.divider()

    # ── SKU filter — applied globally to all sections below ───────────
    cat_col_key = st.session_state.get("co_cat_col", "— none —")
    if (not company_df.empty and cat_col_key and cat_col_key != "— none —"
            and cat_col_key in company_df.columns):
        sku_all = sorted(company_df[cat_col_key].dropna().unique().tolist())
        selected_skus_global = st.multiselect(
            f"Filter by {cat_col_key} — applies to all charts below",
            options=sku_all,
            default=sku_all,
            key="global_sku_filter",
            help="Select only the products relevant to the pipeline signal you are testing."
        )
        if selected_skus_global:
            company_df_filtered = (
                company_df[company_df[cat_col_key].isin(selected_skus_global)]
                .select_dtypes(include=[np.number])
                .groupby(level=0).sum()
            )
        else:
            company_df_filtered = company_df.select_dtypes(include=[np.number]).groupby(level=0).sum()
    else:
        company_df_filtered = company_df.select_dtypes(include=[np.number])
        if company_df_filtered.index.duplicated().any():
            company_df_filtered = company_df_filtered.groupby(level=0).sum()

    # ── 2. Rebase comparison ──────────────────────────────────────────
    st.markdown("### 2. Rebase Comparison (Both Series = 100 at Base Period)")
    st.caption(
        "Rebasing removes unit differences. A value of 108 means 8% above the base period — "
        "directly comparable regardless of whether the original unit was dollars, kilograms, or an index."
    )

    pipeline_df = results.get("merged", pd.DataFrame()) if results else pd.DataFrame()
    if not isinstance(pipeline_df, pd.DataFrame):
        pipeline_df = pd.DataFrame()
    pipeline_raw_cols = (
        [c for c in pipeline_df.columns if not c.endswith("_z") and "lag" not in c]
        if not pipeline_df.empty else []
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        pipe_col = st.selectbox(
            "Pipeline column",
            pipeline_raw_cols if pipeline_raw_cols else ["— run pipeline first —"]
        )
    with col_b:
        company_cols = company_df_filtered.columns.tolist() if not company_df_filtered.empty else []
        co_col = st.selectbox(
            "Company column",
            company_cols if company_cols else ["— upload data first —"]
        )
    with col_c:
        base_year  = st.number_input("Base year",  min_value=2010, max_value=2030, value=2022)
        base_month = st.number_input("Base month", min_value=1,    max_value=12,   value=1)

    if (not pipeline_df.empty and not company_df_filtered.empty
            and pipe_col in pipeline_df.columns and co_col in company_df_filtered.columns):

        base_ts = pd.Timestamp(year=int(base_year), month=int(base_month), day=1)
        rebased_pipe = rebase_series(pipeline_df[pipe_col], base_ts).rename(f"{pipe_col} (rebased)")
        rebased_co   = rebase_series(company_df_filtered[co_col], base_ts).rename(f"{co_col} (rebased)")

        fig_rb = go.Figure()
        fig_rb.add_trace(go.Scatter(x=rebased_pipe.index, y=rebased_pipe,
                                    name=f"{pipe_col} (pipeline)", mode="lines"))
        fig_rb.add_trace(go.Scatter(x=rebased_co.index,   y=rebased_co,
                                    name=f"{co_col} (company)",   mode="lines", line=dict(dash="dash")))
        fig_rb.add_hline(y=100, line_dash="dot", line_color="gray",
                         annotation_text=f"Base = {base_year}-{base_month:02d}")
        fig_rb.update_layout(
            yaxis_title="Index (base period = 100)",
            xaxis_title="Date",
            legend=dict(orientation="h", y=-0.25),
            height=420,
        )
        st.plotly_chart(fig_rb, use_container_width=True)
        st.caption(
            "Values above 100 = growth vs. base period. Values below 100 = contraction. "
            "Gap between lines = divergence between the macro signal and your company's performance."
        )

        rebase_export = pd.concat([rebased_pipe, rebased_co], axis=1)
        download_btn(rebase_export, "rebase_comparison.csv", "Download Rebased Data")
    else:
        st.info("Run the pipeline and upload company data to enable this chart.")

    st.divider()

    # ── 3. Lead-Lag Correlation ───────────────────────────────────────
    st.markdown("### 3. Lead-Lag Correlation")
    st.caption(
        "Finds how many months a pipeline signal (e.g. Google Trends, CPI) leads your company metric. "
        "A peak at lag = 3 means the pipeline signal from 3 months ago best predicts your metric today."
    )

    if not pipeline_df.empty and not company_df_filtered.empty:

        col1, col2, col3 = st.columns(3)
        with col1:
            ll_x = st.selectbox("Leading signal (X)", pipeline_raw_cols, key="ll_x")
        with col2:
            ll_y = st.selectbox("Company metric (Y)", company_df_filtered.columns.tolist(), key="ll_y")
        with col3:
            max_lag = st.slider("Max lag (months)", 3, 18, 12)

        detrend_toggle = st.checkbox(
            "First-difference (detrend) before correlating",
            value=False,
            help=(
                "Removes shared long-run trends before computing correlation. "
                "Recommended when both series are trending upward over time — "
                "raw Pearson on trending series can show high correlation even with no real relationship."
            ),
        )

        if ll_x in pipeline_df.columns and ll_y in company_df_filtered.columns:
            x_s = pipeline_df[ll_x].dropna()
            y_s = company_df_filtered[ll_y].dropna()
            corr_series, pval_series, n_series = lead_lag_corr(x_s, y_s, max_lag, detrend=detrend_toggle)

            if corr_series.isna().all():
                st.warning("Not enough overlapping data to compute correlation. Try a longer date range or a different signal.")
            else:
                best_lag  = int(corr_series.abs().idxmax())
                best_corr = corr_series.iloc[best_lag]
                best_pval = pval_series.iloc[best_lag]
                best_n    = n_series.iloc[best_lag]

                sig_label = (
                    "p < 0.05 — statistically significant" if best_pval < 0.05
                    else f"p = {best_pval:.3f} — not significant at 95%"
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Strongest lag", f"{best_lag} months")
                m2.metric("Correlation (r)", f"{best_corr:.3f}")
                m3.metric("Significance", sig_label, f"n = {int(best_n)} obs")

                bar_colors = []
                for i in corr_series.index:
                    if i == best_lag:
                        bar_colors.append("crimson")
                    elif pval_series[i] < 0.05:
                        bar_colors.append("steelblue")
                    else:
                        bar_colors.append("lightgray")

                fig_ll = go.Figure(go.Bar(
                    x=[f"{l}m" for l in corr_series.index],
                    y=corr_series.values,
                    marker_color=bar_colors,
                    customdata=np.stack([pval_series.values, n_series.values], axis=-1),
                    hovertemplate="Lag: %{x}<br>r = %{y:.3f}<br>p = %{customdata[0]:.3f}<br>n = %{customdata[1]}<extra></extra>",
                ))
                fig_ll.add_hline(y=0, line_color="gray")
                fig_ll.update_layout(
                    xaxis_title="Lag (months X leads Y)",
                    yaxis_title="Pearson Correlation (r)",
                    height=380,
                )
                st.plotly_chart(fig_ll, use_container_width=True)
                st.caption(
                    "Red = strongest lag. Blue = significant at p < 0.05. Gray = not significant. "
                    "Hover for exact r, p-value, and sample size at each lag. "
                    + ("First-differenced series shown." if detrend_toggle else "Raw series shown — enable detrending if both series trend over time.")
                )
    else:
        st.info("Run the pipeline and upload company data to enable lead-lag analysis.")

    st.divider()

    # ── 5. Category Growth vs. Your Growth ───────────────────────────
    st.markdown("### 4. Category Growth vs. Your Growth")
    st.caption(
        "Compares the YoY % change of a category signal (e.g. Google Trends term, CPI sub-index) "
        "against your company metric's YoY % change. "
        "If the category is growing faster than you → you are losing share in that sub-segment."
    )

    if not pipeline_df.empty and not company_df_filtered.empty:
        col1, col2 = st.columns(2)
        with col1:
            cat_col = st.selectbox("Category signal", pipeline_raw_cols, key="cat_col")
        with col2:
            co_col2 = st.selectbox("Company metric", company_df_filtered.columns.tolist(), key="co_col2")

        if cat_col in pipeline_df.columns and co_col2 in company_df_filtered.columns:
            cat_yoy = pipeline_df[cat_col].pct_change(12) * 100
            co_yoy  = company_df_filtered[co_col2].pct_change(12) * 100

            fig_gr = go.Figure()
            fig_gr.add_trace(go.Scatter(x=cat_yoy.index, y=cat_yoy, name=f"{cat_col} (category YoY %)", mode="lines"))
            fig_gr.add_trace(go.Scatter(x=co_yoy.index,  y=co_yoy,  name=f"{co_col2} (company YoY %)",  mode="lines", line=dict(dash="dash")))
            fig_gr.add_hline(y=0, line_dash="dot", line_color="gray")
            fig_gr.update_layout(
                yaxis_title="YoY % Change",
                xaxis_title="Date",
                legend=dict(orientation="h", y=-0.25),
                height=400,
            )
            st.plotly_chart(fig_gr, use_container_width=True)

            # Gap analysis: positive gap = category growing faster than company
            gap = (cat_yoy - co_yoy).dropna()
            if not gap.empty:
                latest_gap = gap.iloc[-1]
                direction  = "category outpacing company" if latest_gap > 0 else "company outpacing category"
                color      = "inverse" if latest_gap > 0 else "normal"
                st.metric("Latest share gap (category YoY − company YoY)", f"{latest_gap:+.1f} pp", direction, delta_color=color)
                st.caption("A positive gap means the category is growing faster than your metric — potential share loss indicator.")
    else:
        st.info("Run the pipeline and upload company data to enable this analysis.")

    st.divider()

    # ── 6. Search Momentum ───────────────────────────────────────────
    st.markdown("### 5. Search Momentum")
    st.caption(
        "Compares each search term's current level against its 3-month moving average. "
        "If current > MA3 the term is **accelerating** — demand is building. "
        "If current < MA3 it is **decelerating** — early warning of slowing interest."
    )

    if results and not results["digital"].empty:
        digital = results["digital"]
        trend_raw_cols = [c for c in digital.columns if not c.endswith("_z") and "lag" not in c]

        mom_threshold = st.slider(
            "Momentum threshold (%)",
            min_value=1, max_value=20, value=5,
            help="A term is Accelerating if current > MA3 by more than this %, Decelerating if below by more than this %.",
        )

        momentum_rows = []
        for col in trend_raw_cols:
            s = digital[col].dropna()
            if len(s) < 4:
                continue
            ma3     = s.rolling(3).mean()
            current = s.iloc[-1]
            ma3_val = ma3.iloc[-1]
            mom_pct = ((current / ma3_val) - 1) * 100 if ma3_val != 0 else 0
            label   = col.replace("trends_", "").replace("_", " ")
            status  = "Accelerating" if mom_pct > mom_threshold else ("Decelerating" if mom_pct < -mom_threshold else "Stable")
            momentum_rows.append({
                "Term":             label,
                "Current":          round(current, 1),
                "3-Month Avg":      round(ma3_val, 1),
                "Momentum %":       round(mom_pct, 1),
                "Status":           status,
            })

        if momentum_rows:
            mom_df = pd.DataFrame(momentum_rows).sort_values("Momentum %", ascending=False)

            fig_mom = px.bar(
                mom_df, x="Term", y="Momentum %",
                color="Status",
                color_discrete_map={"Accelerating": "green", "Stable": "steelblue", "Decelerating": "crimson"},
                title="Search Term Momentum vs. 3-Month Average",
            )
            fig_mom.add_hline(y=mom_threshold,  line_dash="dash", line_color="green",  annotation_text=f"+{mom_threshold}% threshold")
            fig_mom.add_hline(y=-mom_threshold, line_dash="dash", line_color="crimson", annotation_text=f"-{mom_threshold}% threshold")
            fig_mom.add_hline(y=0,  line_color="gray")
            fig_mom.update_layout(xaxis_tickangle=-30, height=420)
            st.plotly_chart(fig_mom, use_container_width=True)
            st.dataframe(mom_df, use_container_width=True, hide_index=True)
    else:
        st.info("Run the pipeline with Layer 3 enabled to see search momentum.")

    st.divider()

    # ── 7. Price Sensitivity Signal ──────────────────────────────────
    st.markdown("### 6. Price Sensitivity Signal")
    st.caption(
        "Trade-down search terms (e.g. 'cheap coffee', 'store brand mayo') plotted alongside CPI. "
        "When price-sensitivity searches spike as CPI rises → consumers are feeling the squeeze. "
        "Use the sidebar to customise the terms, then click **Fetch Custom Trends**."
    )

    macro_df = results["macro"] if results and not results["macro"].empty else pd.DataFrame()

    if custom_trends and not custom_trends["price_sensitivity"].empty:
        ps_df  = custom_trends["price_sensitivity"]
        ps_cols = ps_df.columns.tolist()

        fig_ps = go.Figure()
        # CPI on secondary y-axis
        cpi_ref_col = next((c for c in ("cpi_food_at_home", "cpi_nonalcoholic_bev") if not macro_df.empty and c in macro_df.columns), None)
        if cpi_ref_col:
            overlap = macro_df.index.intersection(ps_df.index)
            if len(overlap) > 0:
                cpi_s = macro_df[cpi_ref_col].reindex(ps_df.index, method="nearest")
                fig_ps.add_trace(go.Scatter(
                    x=cpi_s.index, y=cpi_s, name="CPI All Items",
                    mode="lines", line=dict(color="black", dash="dot"), yaxis="y2"
                ))
        for col in ps_cols:
            fig_ps.add_trace(go.Scatter(x=ps_df.index, y=ps_df[col],
                                         name=col.replace("_", " "), mode="lines"))
        fig_ps.update_layout(
            xaxis_title="Date",
            yaxis=dict(title="Search Interest (0–100)"),
            yaxis2=dict(title="CPI Index", overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", y=-0.3),
            height=430,
        )
        st.plotly_chart(fig_ps, use_container_width=True)
        download_btn(ps_df, "price_sensitivity_trends.csv", "Download Price Sensitivity Data")
    else:
        st.info("Enter price sensitivity terms in the sidebar and click **Fetch Custom Trends**.")

    st.divider()

    # ── 8. Competitive Brand Tracking ────────────────────────────────
    st.markdown("### 7. Competitive Brand Tracking")
    st.caption(
        "Share of Search between your brand and competitors — a free, real-time market share proxy. "
        "A rising share = gaining mindshare. A falling share = competitors gaining ground. "
        "Enter brand names in the sidebar and click **Fetch Custom Trends**."
    )

    if custom_trends and not custom_trends["competitive"].empty:
        comp_df   = custom_trends["competitive"]
        comp_cols = comp_df.columns.tolist()

        # Raw interest over time
        st.markdown("#### Search Interest Over Time")
        fig_comp = go.Figure()
        for col in comp_cols:
            is_your_brand = your_brand.strip().lower() in col.lower()
            fig_comp.add_trace(go.Scatter(
                x=comp_df.index, y=comp_df[col],
                name=col.replace("_", " "),
                mode="lines",
                line=dict(width=3 if is_your_brand else 1.5,
                          dash="solid" if is_your_brand else "dot"),
            ))
        fig_comp.update_layout(
            yaxis_title="Search Interest (0–100)", xaxis_title="Date",
            legend=dict(orientation="h", y=-0.25), height=380,
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        # Share of search
        if len(comp_cols) >= 2:
            st.markdown("#### Share of Search (%)")
            sos_comp = share_of_search(comp_df, comp_cols)
            fig_sos2 = go.Figure()
            for col in sos_comp.columns:
                is_your_brand = your_brand.strip().lower() in col.lower()
                fig_sos2.add_trace(go.Scatter(
                    x=sos_comp.index, y=sos_comp[col],
                    name=col.replace("_", " "),
                    mode="lines", stackgroup="one", groupnorm="percent",
                    line=dict(width=2 if is_your_brand else 1),
                ))
            fig_sos2.update_layout(
                yaxis_title="Share (%)", xaxis_title="Date",
                legend=dict(orientation="h", y=-0.25), height=350,
            )
            st.plotly_chart(fig_sos2, use_container_width=True)

            # Latest snapshot
            latest = sos_comp.iloc[-1].sort_values(ascending=False).reset_index()
            latest.columns = ["Brand / Term", "Share of Search (%)"]
            latest["Share of Search (%)"] = latest["Share of Search (%)"].round(1)
            st.markdown(f"**Latest snapshot ({sos_comp.index[-1].strftime('%b %Y')})**")
            st.dataframe(latest, use_container_width=True, hide_index=True)

        download_btn(comp_df, "competitive_brand_trends.csv", "Download Competitive Data")
    else:
        st.info("Enter your brand and competitor names in the sidebar and click **Fetch Custom Trends**.")


# ── DEMAND FORECAST ──────────────────────────────────────────────────
with tab_forecast:
    st.subheader("Demand Forecast")
    st.caption(
        "Upload your internal Power BI sales data to generate quantity forecasts and order recommendations. "
        "Data is loaded directly into your local browser session — nothing leaves your machine."
    )

    # ── 1. Upload & Column Mapping ────────────────────────────────────
    st.markdown("### 1. Upload Internal Sales Data")
    st.markdown(
        "Export from Power BI as **CSV or Excel**. "
        "Required: a date column and units sold. "
        "Optional but recommended: inventory on hand, SKU/product identifier, unit price."
    )

    internal_file = st.file_uploader(
        "Upload sales data (CSV or Excel)", type=["csv", "xlsx", "xls"], key="internal_upload"
    )

    raw_internal = pd.DataFrame()
    if internal_file:
        try:
            if internal_file.name.lower().endswith((".xlsx", ".xls")):
                raw_internal = pd.read_excel(internal_file)
            else:
                try:
                    raw_internal = pd.read_csv(internal_file)
                except UnicodeDecodeError:
                    internal_file.seek(0)
                    raw_internal = pd.read_csv(internal_file, encoding="latin-1")
            st.success(f"File loaded: {len(raw_internal):,} rows × {len(raw_internal.columns)} columns")
            st.dataframe(raw_internal.head(3), use_container_width=True)
        except Exception as e:
            st.error(f"Could not read file: {e}")

    if not raw_internal.empty:
        st.markdown("#### Map Your Columns")
        st.caption("Match your Power BI column names to the fields the forecast model expects. Primary metric can be units, cash, revenue, or any numeric column.")

        all_cols  = raw_internal.columns.tolist()
        none_opt  = "— not available —"

        def _guess(keywords, cols, with_none=False):
            """Return index of best-matching column, or 0 (or none_opt index)."""
            lower = [c.lower() for c in cols]
            for kw in keywords:
                for i, c in enumerate(lower):
                    if kw in c:
                        return i
            return 0 if not with_none else 0

        date_kw  = ["date", "snapshot", "period", "month", "time"]
        units_kw = ["qty", "quantity", "units", "sold", "total qty", "volume"]
        sku_kw   = ["sku", "item", "product", "name", "description", "desc"]
        inv_kw   = ["inv", "inventory", "stock", "on hand", "onhand"]
        price_kw = ["price", "unit price", "cost", "usd", "$"]

        with_none = [none_opt] + all_cols

        col1, col2, col3 = st.columns(3)
        with col1:
            map_date  = st.selectbox("Date column *",    all_cols,  key="map_date",
                                     index=_guess(date_kw,  all_cols))
            map_units = st.selectbox("Primary metric *", all_cols,  key="map_units",
                                     index=_guess(units_kw, all_cols),
                                     help="Units sold, total cash, revenue — any numeric column to forecast")
        with col2:
            map_sku   = st.selectbox("SKU / Product",       with_none, key="map_sku",
                                     index=_guess(sku_kw,   all_cols) + 1)
            map_inv   = st.selectbox("Inventory on hand",   with_none, key="map_inv",
                                     index=_guess(inv_kw,   all_cols) + 1)
        with col3:
            map_price = st.selectbox("Unit price",          with_none, key="map_price",
                                     index=_guess(price_kw, all_cols) + 1)

        if st.button("Process Data", type="primary", key="process_internal"):
            try:
                processed = raw_internal.copy()
                processed[map_date] = pd.to_datetime(processed[map_date])
                processed = processed.set_index(map_date).sort_index()
                processed.index = processed.index.to_period("M").to_timestamp()
                processed.index.name = "date"

                rename_map = {map_units: "units_sold"}
                if map_sku   != none_opt: rename_map[map_sku]   = "sku"
                if map_inv   != none_opt: rename_map[map_inv]   = "inventory_on_hand"
                if map_price != none_opt: rename_map[map_price] = "price"
                processed = processed.rename(columns=rename_map)

                # Keep mapped columns plus all remaining numeric columns
                mapped = [c for c in ["sku", "units_sold", "inventory_on_hand", "price"] if c in processed.columns]
                extra  = [c for c in processed.columns
                          if c not in mapped
                          and pd.api.types.is_numeric_dtype(processed[c])]
                processed = processed[mapped + extra]

                for col in ["units_sold", "inventory_on_hand", "price"]:
                    if col in processed.columns:
                        processed[col] = pd.to_numeric(processed[col], errors="coerce")

                # Derive stockout flag
                if "inventory_on_hand" in processed.columns:
                    processed["stockout_flag"] = processed["inventory_on_hand"] <= 0

                st.session_state.internal_df        = processed
                st.session_state.forecast_result    = None
                st.session_state.eval_metrics       = None
                st.session_state.primary_metric_col = map_units
                st.session_state.inv_col_label      = map_inv if map_inv != none_opt else None
                st.success("Data processed. Scroll down to review and forecast.")
            except Exception as e:
                st.error(f"Processing failed: {e}")

    internal_df = st.session_state.get("internal_df")

    if internal_df is not None and not internal_df.empty:
        st.divider()

        # ── 2. Data Summary ───────────────────────────────────────────
        st.markdown("### 2. Data Summary")

        has_sku = "sku" in internal_df.columns
        has_inv = "inventory_on_hand" in internal_df.columns

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Date range",
                  f"{internal_df.index.min().strftime('%b %Y')} – {internal_df.index.max().strftime('%b %Y')}")
        c2.metric("Months of data", len(internal_df.index.unique()))
        primary_label = st.session_state.get("primary_metric_col", "Primary metric")
        c3.metric(f"Total {primary_label}", f"{internal_df['units_sold'].sum():,.0f}")
        inv_label = st.session_state.get("inv_col_label")
        if "stockout_flag" in internal_df.columns and inv_label:
            n_stockout = int(internal_df["stockout_flag"].sum())
            c4.metric(f"{inv_label} — zero periods", n_stockout,
                      "months with no inventory" if n_stockout > 0 else "none detected")

        if has_sku:
            sku_list = sorted(internal_df["sku"].dropna().unique().tolist())
            st.caption(f"SKUs detected: {', '.join(str(s) for s in sku_list)}")
        else:
            sku_list = []

        # Historical chart
        st.markdown(f"#### Historical {primary_label}")
        if has_sku:
            sel_sku = st.selectbox("SKU", sku_list, key="sku_summary")
            plot_df = internal_df[internal_df["sku"] == sel_sku]
        else:
            plot_df = internal_df

        # Aggregate to one row per month (matches what the model trains on)
        agg_cols = {"units_sold": "sum"}
        if "stockout_flag" in plot_df.columns:
            agg_cols["stockout_flag"] = "any"
        plot_df = plot_df.groupby(plot_df.index).agg(agg_cols)

        fig_hist = go.Figure()
        fig_hist.add_trace(go.Bar(
            x=plot_df.index, y=plot_df["units_sold"],
            name=primary_label, marker_color="steelblue"
        ))
        if "stockout_flag" in plot_df.columns and plot_df["stockout_flag"].any():
            for dt in plot_df[plot_df["stockout_flag"]].index:
                fig_hist.add_vline(x=dt, line_dash="dash", line_color="red", opacity=0.5)
            fig_hist.add_trace(go.Scatter(
                x=[None], y=[None], mode="lines",
                line=dict(color="red", dash="dash"), name="Stockout period"
            ))
        fig_hist.update_layout(
            xaxis_title="Date", yaxis_title=primary_label, height=350,
            legend=dict(orientation="h", y=-0.25)
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        if "stockout_flag" in plot_df.columns and plot_df["stockout_flag"].any():
            st.warning(
                "Stockout periods detected (red dashed lines). Sales recorded during these months understate true demand. "
                "The forecast model excludes these periods from training to avoid learning artificially low demand."
            )

        st.divider()

        # ── 3. Demand Forecast ────────────────────────────────────────
        st.markdown("### 3. Demand Forecast")

        if not PROPHET_OK:
            st.error(
                "Prophet is not installed. Run the following in your terminal then restart the app:\n\n"
                "```\npip install prophet\n```"
            )
        else:
            col1, col2 = st.columns(2)
            with col1:
                if has_sku:
                    forecast_sku  = st.selectbox("SKU to forecast", sku_list, key="forecast_sku")
                    fc_base       = internal_df[internal_df["sku"] == forecast_sku].copy()
                else:
                    fc_base       = internal_df.copy()

            with col2:
                horizon = CONFIG["forecast"]["horizon_months"]
                lead    = CONFIG["forecast"]["lead_time_months"]
                st.info(f"Forecasting **{horizon} months** ahead | Order lead time: **{lead} months** (set in sidebar)")

            # Metric selector
            has_price    = "price" in fc_base.columns
            numeric_cols = [c for c in fc_base.select_dtypes(include="number").columns
                            if c not in ("stockout_flag", "inventory_on_hand", "price")]
            metric_options = [primary_label]
            if has_price:
                metric_options.append("Total Revenue (units × price)")
            metric_options.append("Custom")

            forecast_metric = st.selectbox("Forecast metric", metric_options, key="forecast_metric")

            if forecast_metric == primary_label:
                target_col   = "units_sold"
                fc_input     = fc_base[["units_sold"]].copy()
                y_axis_label = primary_label
            elif forecast_metric == "Total Revenue (units × price)":
                fc_base["revenue"] = fc_base["units_sold"] * fc_base["price"]
                target_col   = "revenue"
                fc_input     = fc_base[["revenue"]].copy()
                y_axis_label = "Revenue ($)"
            else:
                custom_col   = st.selectbox("Select column to forecast", numeric_cols, key="custom_metric_col")
                target_col   = custom_col
                fc_input     = fc_base[[custom_col]].copy()
                y_axis_label = custom_col

            if "stockout_flag" in fc_base.columns:
                fc_input["stockout_flag"] = fc_base["stockout_flag"]

            # ── Regressors ────────────────────────────────────────────────
            macro_df   = results["macro"]   if results and not results.get("macro",   pd.DataFrame()).empty else pd.DataFrame()
            digital_df = results["digital"] if results and not results.get("digital", pd.DataFrame()).empty else pd.DataFrame()
            regressors_df = None

            # --- Price regressor ---
            use_price = False
            if has_price and forecast_metric == primary_label:
                use_price = st.checkbox(
                    "Include price as regressor",
                    value=True,
                    help="Adds unit price as a demand signal. Only available when forecasting Units Sold — revenue already embeds price."
                )
                if use_price:
                    price_hist = fc_base[["price"]].dropna().copy()
                    price_hist = price_hist[~price_hist.index.duplicated(keep="last")]
                    last_price = float(round(price_hist["price"].iloc[-1], 2))
                    with st.expander("Price scenario (optional override)", expanded=False):
                        st.caption(
                            "By default the forecast carries the last known price forward. "
                            "Enter a projected price to model the demand impact of a planned price change."
                        )
                        proj_price = st.number_input(
                            "Projected price (forecast period)",
                            min_value=0.01, value=last_price, step=0.01, format="%.2f",
                            help=f"Current last known price: ${last_price:.2f}"
                        )
                    price_reg = price_hist.reset_index()
                    price_reg.columns = ["ds", "price"]
                    price_reg["ds"] = pd.to_datetime(price_reg["ds"])
                    regressors_df = price_reg

            # --- Google Trends regressors ---
            use_trends = False
            if not digital_df.empty:
                trend_cols = [c for c in digital_df.columns if c.startswith("trends_")]
                if trend_cols:
                    selected_trends = st.multiselect(
                        "Google Trends regressors",
                        options=trend_cols,
                        default=[],
                        format_func=lambda c: c.replace("trends_", "").replace("_", " ").title(),
                        help="Add brand search volume as demand signals. Select terms relevant to the SKU you are forecasting."
                    )
                    if selected_trends:
                        use_trends = True
                        trends_reg = digital_df[selected_trends].copy()
                        trends_reg = trends_reg[~trends_reg.index.duplicated(keep="last")]
                        trends_reg = trends_reg.reset_index()
                        trends_reg.columns = ["ds"] + selected_trends
                        trends_reg["ds"] = pd.to_datetime(trends_reg["ds"])
                        if regressors_df is not None:
                            regressors_df = regressors_df.merge(trends_reg, on="ds", how="outer")
                        else:
                            regressors_df = trends_reg
            elif results is not None:
                st.caption("Run the pipeline to enable Google Trends regressors.")

            # --- Macro regressors ---
            use_macro = False
            if not macro_df.empty and all(c in macro_df.columns for c in ("rdpi", "grocery_sales")):
                use_macro = st.checkbox(
                    "Include macro regressors (RDPI + Grocery Sales)",
                    value=True,
                    help="Adds YoY % change of Real Disposable Income and Grocery Sales as demand signals. Requires pipeline to have been run."
                )
                if use_macro:
                    reg = macro_df[["rdpi", "grocery_sales"]].copy()
                    reg.index = pd.to_datetime(reg.index)
                    reg = reg[~reg.index.duplicated(keep="last")]
                    reg["rdpi_yoy"]          = reg["rdpi"].pct_change(12).shift(1)
                    reg["grocery_sales_yoy"] = reg["grocery_sales"].pct_change(12).shift(1)
                    reg = reg[["rdpi_yoy", "grocery_sales_yoy"]].dropna()
                    macro_reg = reg.reset_index()
                    macro_reg.columns = ["ds"] + [c for c in macro_reg.columns if c != macro_reg.columns[0]]
                    macro_reg["ds"] = pd.to_datetime(macro_reg["ds"])

                    if regressors_df is not None:
                        regressors_df = regressors_df.merge(macro_reg, on="ds", how="outer")
                    else:
                        regressors_df = macro_reg

                    # Scenario sliders — override flat carry-forward for future periods
                    last_rdpi_yoy    = float(round(reg["rdpi_yoy"].iloc[-1] * 100, 1))
                    last_grocery_yoy = float(round(reg["grocery_sales_yoy"].iloc[-1] * 100, 1))
                    with st.expander("Macro scenario (optional override)", expanded=False):
                        st.caption(
                            "By default the forecast carries the last known macro velocity forward. "
                            "Adjust these to scenario-test a different macro environment over the forecast horizon."
                        )
                        sc1, sc2 = st.columns(2)
                        rdpi_override = sc1.slider(
                            "RDPI YoY % (forecast period)",
                            min_value=-20.0, max_value=20.0,
                            value=last_rdpi_yoy, step=0.5,
                            help=f"Current last known: {last_rdpi_yoy}%"
                        )
                        grocery_override = sc2.slider(
                            "Grocery Sales YoY % (forecast period)",
                            min_value=-20.0, max_value=20.0,
                            value=last_grocery_yoy, step=0.5,
                            help=f"Current last known: {last_grocery_yoy}%"
                        )
                        last_known_date = regressors_df["ds"].max()
                        future_mask = regressors_df["ds"] > last_known_date
                        regressors_df.loc[future_mask, "rdpi_yoy"]          = rdpi_override / 100
                        regressors_df.loc[future_mask, "grocery_sales_yoy"] = grocery_override / 100
            elif macro_df.empty:
                st.caption("Run the pipeline to enable macro regressors.")

            # Inject projected price into future rows of regressors_df
            if use_price and regressors_df is not None:
                last_price_date = price_reg["ds"].max()
                future_price_mask = regressors_df["ds"] > last_price_date
                regressors_df.loc[future_price_mask, "price"] = proj_price

            use_regressors = use_price or use_trends or use_macro

            if st.button("Run Forecast", type="primary", key="run_forecast_btn"):
                with st.spinner("Fitting Prophet model..."):
                    result = run_prophet_forecast(fc_input, target_col, horizon,
                                                  regressors_df=regressors_df if use_regressors else None)
                    st.session_state.forecast_result = result
                    st.session_state.forecast_ylabel = y_axis_label

                    if result and "error" not in result:
                        tr   = result["training_df"]
                        fc_  = result["forecast"]
                        insample = fc_[fc_["ds"].isin(tr["ds"])][["ds", "yhat"]].merge(tr, on="ds")
                        insample["yhat"] = insample["yhat"].clip(lower=0)
                        y_true = insample["y"].values
                        y_pred = insample["yhat"].values
                        avg_   = float(y_true.mean())
                        mae_   = float(np.mean(np.abs(y_true - y_pred)))
                        rmse_  = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
                        sum_true = np.sum(np.abs(y_true))
                        wmape_ = float(np.sum(np.abs(y_true - y_pred)) / sum_true * 100) if sum_true > 0 else None
                        ss_res = float(np.sum((y_true - y_pred) ** 2))
                        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
                        r2_    = round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else None

                        # Extract regressor coefficients in interpretable units (per 1 percentage-point)
                        reg_coefs = {}
                        fitted_model = result.get("model")
                        reg_cols_    = result.get("reg_cols", [])
                        if fitted_model and reg_cols_:
                            for i, name in enumerate(reg_cols_):
                                beta = float(np.nanmean(fitted_model.params["beta"][:, i]))
                                std  = fitted_model.extra_regressors[name]["std"]
                                reg_coefs[name] = round(beta * fitted_model.y_scale / std * 0.01, 2)

                        st.session_state.eval_metrics = {
                            "sku":          forecast_sku if has_sku else "All SKUs",
                            "metric":       y_axis_label,
                            "train_months": len(tr),
                            "avg":          round(avg_,  1),
                            "mae":          round(mae_,  1),
                            "rmse":         round(rmse_, 1),
                            "wmape":        round(wmape_, 1) if wmape_ is not None else None,
                            "horizon":      horizon,
                            "r2":           r2_,
                            "reg_coefs":    reg_coefs,
                        }

            fc_result = st.session_state.get("forecast_result")

            if fc_result:
                if "error" in fc_result:
                    st.error(fc_result["error"])
                else:
                    forecast    = fc_result["forecast"]
                    training_df = fc_result["training_df"]
                    cutoff      = training_df["ds"].max()
                    future_fc   = forecast[forecast["ds"] > cutoff].copy()

                    # Forecast chart
                    st.markdown("#### Forecast vs. Historical")
                    fig_fc = go.Figure()

                    # Confidence interval band
                    fig_fc.add_trace(go.Scatter(
                        x=pd.concat([future_fc["ds"], future_fc["ds"].iloc[::-1]]),
                        y=pd.concat([
                            future_fc["yhat_upper"].clip(lower=0),
                            future_fc["yhat_lower"].clip(lower=0).iloc[::-1]
                        ]),
                        fill="toself",
                        fillcolor="rgba(70,130,180,0.15)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="80% confidence interval",
                    ))

                    # Historical actuals
                    fig_fc.add_trace(go.Bar(
                        x=training_df["ds"], y=training_df["y"],
                        name="Actual (training data)", marker_color="steelblue", opacity=0.7
                    ))

                    # Forecast line (full range, including in-sample fit)
                    fig_fc.add_trace(go.Scatter(
                        x=forecast["ds"], y=forecast["yhat"].clip(lower=0),
                        name="Model fit / Forecast",
                        mode="lines", line=dict(color="darkorange", width=2)
                    ))

                    fig_fc.add_shape(
                        type="line", xref="x", yref="paper",
                        x0=str(cutoff), x1=str(cutoff), y0=0, y1=1,
                        line=dict(dash="dash", color="gray")
                    )
                    fig_fc.add_annotation(
                        x=str(cutoff), yref="paper", y=1,
                        text="Forecast start", showarrow=False,
                        xanchor="left", yanchor="top",
                        font=dict(color="gray")
                    )
                    fig_fc.update_layout(
                        xaxis_title="Date",
                        yaxis_title=st.session_state.get("forecast_ylabel", "Units"),
                        legend=dict(orientation="h", y=-0.25), height=430
                    )
                    st.plotly_chart(fig_fc, use_container_width=True)

                    # R² + model equation
                    em = st.session_state.get("eval_metrics", {}) or {}
                    r2_val    = em.get("r2")
                    reg_coefs = em.get("reg_coefs", {})
                    if r2_val is not None:
                        eq_parts = ["trend", "seasonality"]
                        labels = {
                            "price":             "Price ($)",
                            "rdpi_yoy":          "RDPI YoY%",
                            "grocery_sales_yoy": "Grocery Sales YoY%",
                            **{c: c.replace("trends_", "").replace("_", " ").title() for c in reg_coefs if c.startswith("trends_")},
                        }
                        for col, coef in reg_coefs.items():
                            sign  = "+" if coef >= 0 else "–"
                            label = labels.get(col, col)
                            eq_parts.append(f"{sign} {abs(coef):,.1f} × {label}")
                        eq_str = "ŷ = " + " + ".join(eq_parts[:2])
                        if len(eq_parts) > 2:
                            eq_str += " " + " ".join(eq_parts[2:])
                        r2_color = "green" if r2_val >= 0.7 else ("orange" if r2_val >= 0.4 else "red")
                        st.markdown(
                            f"**R² = :{r2_color}[{r2_val:.4f}]** &nbsp;&nbsp; `{eq_str}`",
                            help="R² measures in-sample fit (1.0 = perfect). Coefficients show demand change per 1 percentage-point shift in each signal."
                        )

                    # Forecast table
                    st.markdown("#### Monthly Forecast")
                    ft = future_fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
                    fc_col = st.session_state.get("forecast_ylabel", "Forecast")
                    ft.columns = ["Month", fc_col, "Lower bound", "Upper bound"]
                    for c in [fc_col, "Lower bound", "Upper bound"]:
                        ft[c] = ft[c].clip(lower=0).round(0).astype(int)
                    ft["Month"] = ft["Month"].dt.strftime("%b %Y")
                    st.dataframe(ft, use_container_width=True, hide_index=True)

                    st.divider()

                    # ── 4. Order Recommendation ───────────────────────
                    st.markdown("### 4. Order Recommendation")

                    target_idx   = min(lead - 1, len(future_fc) - 1)
                    fc_at_lead   = int(max(0, future_fc["yhat"].iloc[target_idx]))
                    low_at_lead  = int(max(0, future_fc["yhat_lower"].iloc[target_idx]))
                    high_at_lead = int(max(0, future_fc["yhat_upper"].iloc[target_idx]))
                    target_label = future_fc["ds"].iloc[target_idx].strftime("%b %Y")

                    r1, r2, r3 = st.columns(3)
                    ord_label = st.session_state.get("forecast_ylabel", "units")
                    r1.metric(
                        f"Forecasted demand ({target_label})",
                        f"{fc_at_lead:,} {ord_label}",
                        f"Range: {low_at_lead:,} – {high_at_lead:,} {ord_label}"
                    )

                    current_inv = None
                    if has_inv:
                        inv_series = (
                            internal_df[internal_df["sku"] == forecast_sku]["inventory_on_hand"]
                            if has_sku else internal_df["inventory_on_hand"]
                        )
                        last_inv = inv_series.dropna()
                        if not last_inv.empty:
                            current_inv = int(last_inv.iloc[-1])

                    if current_inv is not None:
                        r2.metric("Current inventory on hand", f"{current_inv:,} {ord_label}")
                        rec_order  = max(0, fc_at_lead  - current_inv)
                        cons_order = max(0, high_at_lead - current_inv)
                        r3.metric(
                            "Recommended order",
                            f"{rec_order:,} {ord_label}",
                            f"Conservative (upper bound): {cons_order:,} {ord_label}"
                        )
                        st.caption(
                            f"Recommended order = forecasted demand at the **{lead}-month lead time** ({target_label}) "
                            f"minus current inventory on hand. "
                            f"Conservative order uses the upper confidence bound to buffer against demand upside."
                        )
                    else:
                        r2.metric("Current inventory on hand", "Not provided")
                        r3.metric("Recommended order", "Upload inventory data to calculate")
                        st.caption(
                            "Map the **Inventory on hand** column when processing your data to unlock the order recommendation."
                        )

                    download_btn(ft, "demand_forecast.csv", "Download Forecast CSV")

    else:
        st.info("Upload and process your Power BI export above to generate a demand forecast.")


# ── ADVANCED ─────────────────────────────────────────────────────────
with tab_advanced:
    # ── Model Evaluation ──────────────────────────────────────────────
    with st.expander("Model Evaluation", expanded=True):
        eval_m = st.session_state.get("eval_metrics")
        if not eval_m:
            st.info("Run a forecast in the Demand Forecast tab to see evaluation metrics here.")
        else:
            st.caption(f"SKU: **{eval_m['sku']}** | Metric: **{eval_m['metric']}** | Training months: **{eval_m['train_months']}** | Horizon: **{eval_m['horizon']} months**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Avg Monthly",  f"{eval_m['avg']:,.1f}")
            c2.metric("MAE",          f"{eval_m['mae']:,.1f}",
                      delta=f"{eval_m['mae']/eval_m['avg']*100:.1f}% of avg" if eval_m['avg'] else None,
                      delta_color="off")
            c3.metric("RMSE",         f"{eval_m['rmse']:,.1f}")
            wmape_val = eval_m.get("wmape")
            if wmape_val is not None:
                c4.metric("WMAPE",    f"{wmape_val:.1f}%",
                          delta="Good" if wmape_val < 20 else ("Acceptable" if wmape_val < 30 else "Weak"),
                          delta_color="normal" if wmape_val < 20 else "off")
            if eval_m.get("r2") is not None:
                adv_coefs = eval_m.get("reg_coefs", {})
                adv_labels = {
                    "price": "Price ($)", "rdpi_yoy": "RDPI YoY%", "grocery_sales_yoy": "Grocery Sales YoY%",
                    **{c: c.replace("trends_", "").replace("_", " ").title() for c in adv_coefs if c.startswith("trends_")},
                }
                adv_parts  = ["trend", "seasonality"]
                for col, coef in adv_coefs.items():
                    sign  = "+" if coef >= 0 else "–"
                    adv_parts.append(f"{sign} {abs(coef):,.1f} × {adv_labels.get(col, col)}")
                adv_eq = "ŷ = " + " + ".join(adv_parts[:2])
                if len(adv_parts) > 2:
                    adv_eq += " " + " ".join(adv_parts[2:])
                st.metric("R²", f"{eval_m['r2']:.4f}")
                st.code(adv_eq, language=None)
            st.caption("All metrics computed on training data (in-sample fit). MAE/RMSE in forecast metric units. WMAPE = weighted % error — standard FMCG metric, not distorted by low-volume months. Industry benchmark: under 20% strong, 20–30% acceptable.")

    # ── Data Dictionary ───────────────────────────────────────────────
    with st.expander("Data Dictionary", expanded=False):
        st.caption("Every column produced by the pipeline. Lagged and Z-score variants follow the same definitions with a suffix applied.")

    DICT_PATH = OUTPUT_DIR / "column_dictionary.csv"

    default_dict = pd.DataFrame([
        # Layer 1 — BLS
        {"Column":"cpi_food_at_home",     "Layer":"1 — Macro","Unit":"Index (1982–84=100)","Source":"BLS CPI-U",             "Description":"CPI sub-index for food purchased at grocery/retail (at home).","Relevance":"Direct shelf-price signal for Brand A, Brand B, and Brand C at retail.","Benchmark":""},
        {"Column":"cpi_nonalcoholic_bev", "Layer":"1 — Macro","Unit":"Index (1982–84=100)","Source":"BLS CPI-U",             "Description":"CPI sub-index for non-alcoholic beverages (coffee, tea, juice, etc.).","Relevance":"Shelf-price signal for Brand B and Brand C. Tracks pass-through from arabica futures.","Benchmark":""},
        {"Column":"cpi_fats_and_oils",    "Layer":"1 — Macro","Unit":"Index (1982–84=100)","Source":"BLS CPI-U",             "Description":"CPI sub-index for fats and oils (butter, margarine, salad dressings, etc.).","Relevance":"Brand A input-cost pass-through proxy. Soybean oil is ~60–65% of mayo COGS.","Benchmark":""},
        {"Column":"rdpi",                 "Layer":"1 — Macro","Unit":"Bil. chained 2017 USD","Source":"BEA via FRED",        "Description":"Real Disposable Personal Income — after-tax income adjusted for inflation.","Relevance":"Demand-side driver. Higher real income supports premium SKUs across all three brands.","Benchmark":""},
        {"Column":"ip09",                 "Layer":"1 — Macro","Unit":"Index (2000=100)",    "Source":"BLS via FRED",          "Description":"Import Price Index for HS-09: Coffee, Tea, Mate & Spices.","Relevance":"Leading indicator of Brand B and Brand C import costs before they flow through to CPI.","Benchmark":""},
        {"Column":"grocery_sales",        "Layer":"1 — Macro","Unit":"Millions USD (SA)",   "Source":"U.S. Census MRTS via FRED","Description":"Monthly retail sales at food and beverage stores (NAICS 445), seasonally adjusted.","Relevance":"Live grocery channel demand proxy. YoY growth contextualises volume trends across all three brands.","Benchmark":""},
        # Layer 2 — Supply Chain
        {"Column":"soybean_oil_zl",  "Layer":"2 — Supply","Unit":"USc/lb",    "Source":"CME via yfinance",       "Description":"CBOT Soybean Oil front-month futures (ZL=F).","Relevance":"Primary Brand A input cost (~60–65% of mayo COGS). Leads CPI Fats & Oils by 2–4 months.","Benchmark":""},
        {"Column":"coffee_arabica",  "Layer":"2 — Supply","Unit":"USc/lb",    "Source":"ICE via yfinance",       "Description":"ICE Arabica Coffee C front-month futures (KC=F).","Relevance":"Primary Brand B green bean input for premium ground coffee and K-cups. Leads cpi_nonalcoholic_bev by 2–4 months.","Benchmark":""},
        {"Column":"coffee_robusta",  "Layer":"2 — Supply","Unit":"USD/tonne", "Source":"ICE via yfinance",       "Description":"ICE Robusta Coffee front-month futures (RC=F).","Relevance":"Secondary Brand B blend input. Robusta trades at a discount to Arabica and moves independently — critical for blended ground coffee and K-cup cost modeling.","Benchmark":""},
        {"Column":"eggs_dozen_usd",  "Layer":"2 — Supply","Unit":"USD/dozen", "Source":"BLS via FRED (APU0000708111)","Description":"BLS average retail price of eggs per dozen (monthly).","Relevance":"Second-largest Brand A input cost (~12% of mayo COGS). Highly sensitive to avian flu outbreaks and feed cost changes.","Benchmark":""},
        # Layer 3 — Digital (Tea / Brand C)
        {"Column":"trends_tea_sweet_tea",     "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'sweet tea'.","Relevance":"Brand C's core category signal. Sweet tea dominates Southern at-home tea consumption.","Benchmark":""},
        {"Column":"trends_tea_iced_tea",      "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'iced tea'.","Relevance":"Broad Brand C category demand signal. Leading indicator of RTD and tea bag purchase intent.","Benchmark":""},
        {"Column":"trends_tea_RTD_tea",       "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'RTD tea' (Ready-to-Drink).","Relevance":"Tracks RTD tea segment growth relevant to Brand C's RTD portfolio.","Benchmark":""},
        {"Column":"trends_tea_brand c_tea",  "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'brand c tea'.","Relevance":"Direct brand demand signal for Brand C. Anchored against 'tea' for scale comparability.","Benchmark":""},
        {"Column":"trends_tea_tea_bags",      "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'tea bags'.","Relevance":"Mainstream tea format signal. Brand C's primary retail SKU format.","Benchmark":""},
        # Layer 3 — Digital (Coffee / Brand B)
        {"Column":"trends_coffee_brand_b", "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'brand b'.","Relevance":"Direct brand demand signal for Brand B. Leading indicator of purchase intent.","Benchmark":""},
        {"Column":"trends_coffee_ground_coffee",      "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'ground coffee'.","Relevance":"Brand B's core format. Category-level demand signal for bagged ground coffee.","Benchmark":""},
        {"Column":"trends_coffee_k_cup_coffee",       "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'k cup coffee'.","Relevance":"Brand B K-cup format signal. Single-serve is the fastest-growing at-home coffee format.","Benchmark":""},
        {"Column":"trends_coffee_cold_brew",          "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'cold brew'.","Relevance":"Brand B cold brew format signal. Leading indicator of premium cold coffee demand.","Benchmark":""},
        # Layer 3 — Digital (Mayo / Brand A)
        {"Column":"trends_mayo_brand_a_mayo", "Layer":"3 — Digital","Unit":"0–100","Source":"Google Trends","Description":"US search interest in 'brand a mayonnaise'.","Relevance":"Direct brand demand signal for Brand A Mayonnaise. Regional brand with Southern concentration.","Benchmark":""},
        # Suffixes
        {"Column":"*_z",       "Layer":"All","Unit":"Dimensionless","Source":"Derived","Description":"Rolling Z-score normalisation: (x − rolling_mean) / rolling_std over 24 months.","Relevance":"Enables cross-layer comparison by removing unit differences. No look-ahead bias.","Benchmark":""},
        {"Column":"*_lag{n}m", "Layer":"All","Unit":"Same as source","Source":"Derived","Description":"Column shifted forward n months (configurable via sidebar).","Relevance":"Aligns commodity futures (2–4 month lead) and search trends (1–2 month lead) with downstream demand effects.","Benchmark":""},
    ])

    if not DICT_PATH.exists():
        default_dict.to_csv(DICT_PATH, index=False)

    # Allow user to upload a customised version
    dict_upload = st.file_uploader("Upload customised dictionary CSV (optional)", type="csv", key="dict_upload")
    if dict_upload:
        try:
            loaded_dict = pd.read_csv(dict_upload)
            loaded_dict.to_csv(DICT_PATH, index=False)
            st.success("Custom dictionary saved.")
        except Exception as e:
            st.error(f"Could not load dictionary: {e}")

    # Load from disk (default or custom)
    try:
        display_dict = pd.read_csv(DICT_PATH)
    except Exception:
        display_dict = default_dict

    # Filter controls
    layers = ["All"] + sorted(display_dict["Layer"].unique().tolist())
    filter_layer = st.selectbox("Filter by layer", layers, key="dict_filter")
    if filter_layer != "All":
        display_dict = display_dict[display_dict["Layer"] == filter_layer]

    search_term = st.text_input("Search column name or description", key="dict_search")
    if search_term:
        mask = (
            display_dict["Column"].str.contains(search_term, case=False, na=False) |
            display_dict["Description"].str.contains(search_term, case=False, na=False) |
            display_dict["Relevance"].str.contains(search_term, case=False, na=False)
        )
        display_dict = display_dict[mask]

    st.dataframe(display_dict, use_container_width=True, hide_index=True)
    download_btn(display_dict, "column_dictionary.csv", "Download Dictionary CSV")

    # ── Pipeline Log ──────────────────────────────────────────────────
    with st.expander("Pipeline Log", expanded=False):
        if not results:
            st.info("Run the pipeline to see logs here.")
        else:
            log_text = "\n".join(results.get("log", []))
            errors        = [l for l in results.get("log", []) if "ERROR" in l or "error" in l.lower()]
            warnings_list = [l for l in results.get("log", []) if "WARNING" in l or "WARN" in l]

            col1, col2 = st.columns(2)
            col1.metric("Errors",   len(errors))
            col2.metric("Warnings", len(warnings_list))

            if errors:
                st.error("Errors detected — check log below")

            st.text_area("Full Log", value=log_text, height=400)
