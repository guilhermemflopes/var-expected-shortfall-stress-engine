import json
from pathlib import Path


def make_cell(cell_type: str, source: str, cell_id: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell = {
        "cell_type": cell_type,
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


cells = [
    make_cell(
        "markdown",
        r'''
# VaR, Expected Shortfall, and Stress Testing Engine

This notebook builds an end-to-end one-day market-risk engine for a diversified ETF portfolio. It compares Historical, Gaussian, Student-t, EWMA, Filtered Historical Simulation, multivariate Student-t Monte Carlo, and EVT-POT risk estimates; attributes tail risk to holdings; performs out-of-sample VaR validation; replays historical crises; evaluates editable hypothetical shocks; and produces covariance-breakdown and reverse-stress diagnostics. Losses are reported as positive magnitudes in both portfolio percentage and U.S. dollars. This is educational research using public data—not investment advice, a regulatory capital model, or a live risk system. Users are responsible for complying with each data provider's terms.
''',
        "cell-01-title",
    ),
    make_cell(
        "code",
        r'''
%pip --disable-pip-version-check -q install "numpy==2.3.5" "pandas==2.2.3" "scipy==1.18.0" "scikit-learn==1.9.0" "matplotlib==3.11.1" "seaborn==0.13.2" "plotly==6.9.0" "requests==2.34.2" "yfinance==1.5.1" "jinja2==3.1.6"
%matplotlib inline

import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import platform
import time
import zipfile
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import seaborn as sns
import yfinance as yf
from IPython.display import Markdown, display
from matplotlib.lines import Line2D
from plotly.subplots import make_subplots
from scipy import stats
from scipy.special import xlogy
from sklearn.covariance import LedoitWolf

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.figsize": (12, 6), "axes.titleweight": "bold"})
pd.options.display.max_columns = 40
pd.options.display.float_format = lambda value: f"{value:,.6f}"

MODEL_VERSION = "1.3.0-publication"
RUN_TIMESTAMP_UTC = pd.Timestamp.now(tz="UTC").isoformat()
RUN_ID = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
package_names = [
    "numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
    "seaborn", "plotly", "requests", "jinja2", "yfinance",
]
version_rows = []
for package_name in package_names:
    try:
        package_version = importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        package_version = "not installed"
    version_rows.append({"Package": package_name, "Version": package_version})

print(f"Model version: {MODEL_VERSION}")
print(f"Run timestamp (UTC): {RUN_TIMESTAMP_UTC}")
print(f"Python {platform.python_version()}")
display(pd.DataFrame(version_rows))
''',
        "cell-02-environment",
    ),
    make_cell(
        "markdown",
        r'''
## Portfolio and model configuration

The release configuration freezes market data through the final completed session before publication. Yahoo's `end` parameter is exclusive. Edit the holdings, portfolio value, confidence levels, or stress matrix here; publication controls require complete configured holdings by default.
''',
        "cell-03-config-intro",
    ),
    make_cell(
        "code",
        r'''
@dataclass(frozen=True)
class RiskConfig:
    portfolio_value_usd: float = 10_000_000.0
    data_start: str = "2007-01-01"
    data_end: Optional[str] = "2026-08-08"  # Exclusive: freezes data through 2026-08-07.
    confidence_levels: Tuple[float, ...] = (0.95, 0.975, 0.99)
    current_risk_lookback: int = 1_000
    backtest_window: int = 500
    trading_days: int = 252
    ewma_lambda: float = 0.94
    monte_carlo_scenarios: int = 100_000
    evt_threshold_quantile: float = 0.90
    minimum_aligned_observations: int = 750
    maximum_download_attempts: int = 3
    random_seed: int = 42
    require_complete_portfolio: bool = True
    allow_synthetic_fallback: bool = True
    allow_synthetic_exports: bool = False


CONFIG = RiskConfig()

PORTFOLIO = pd.DataFrame(
    [
        {"Ticker": "SPY", "Asset": "U.S. Large-Cap Equity", "Asset Class": "Equity", "Weight": 0.35},
        {"Ticker": "TLT", "Asset": "Long U.S. Treasuries", "Asset Class": "Rates", "Weight": 0.25},
        {"Ticker": "GLD", "Asset": "Gold", "Asset Class": "Commodity", "Weight": 0.15},
        {"Ticker": "EEM", "Asset": "Emerging-Market Equity", "Asset Class": "Equity", "Weight": 0.15},
        {"Ticker": "HYG", "Asset": "High-Yield Credit", "Asset Class": "Credit", "Weight": 0.10},
    ]
)

HYPOTHETICAL_SHOCKS = pd.DataFrame.from_dict(
    {
        "Equity crash / flight to quality": {"SPY": -0.25, "TLT": 0.08, "GLD": 0.06, "EEM": -0.32, "HYG": -0.12},
        "Inflation and yield shock": {"SPY": -0.15, "TLT": -0.20, "GLD": 0.12, "EEM": -0.18, "HYG": -0.10},
        "Liquidity crisis": {"SPY": -0.20, "TLT": -0.07, "GLD": -0.10, "EEM": -0.28, "HYG": -0.15},
        "Growth scare / deflation": {"SPY": -0.12, "TLT": 0.15, "GLD": 0.03, "EEM": -0.18, "HYG": -0.09},
        "Risk-on growth surprise": {"SPY": 0.12, "TLT": -0.08, "GLD": -0.05, "EEM": 0.15, "HYG": 0.06},
    },
    orient="index",
)

HISTORICAL_SCENARIOS = {
    "Lehman / deleveraging": ("2008-09-15", "2008-11-20"),
    "U.S. downgrade": ("2011-07-22", "2011-08-19"),
    "Taper tantrum": ("2013-05-22", "2013-06-24"),
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "Inflation / rates shock": ("2022-01-03", "2022-10-12"),
    "Regional-bank stress": ("2023-03-08", "2023-03-17"),
}

if PORTFOLIO["Ticker"].duplicated().any():
    raise ValueError("Portfolio tickers must be unique.")
if not np.isclose(PORTFOLIO["Weight"].sum(), 1.0):
    raise ValueError("Portfolio weights must sum to 1.0 before data validation.")
if any(level <= 0.5 or level >= 1.0 for level in CONFIG.confidence_levels):
    raise ValueError("Confidence levels must lie strictly between 0.5 and 1.0.")
if not 0.0 < CONFIG.ewma_lambda < 1.0:
    raise ValueError("EWMA lambda must lie strictly between zero and one.")

display(PORTFOLIO.style.format({"Weight": "{:.1%}"}))
''',
        "cell-04-config",
    ),
    make_cell(
        "markdown",
        r'''
## Market-data pipeline

The primary path downloads auto-adjusted Yahoo Finance closes and retries failed symbols individually. Publication controls require complete configured holdings. If live data are unusable and synthetic fallback is enabled, the notebook switches to a clearly labeled deterministic demonstration; synthetic CSV and ZIP exports remain blocked unless explicitly authorized.
''',
        "cell-05-data-intro",
    ),
    make_cell(
        "code",
        r'''
def normalize_yahoo_close(raw_data: pd.DataFrame, requested_tickers: Iterable[str]) -> pd.DataFrame:
    if raw_data is None or raw_data.empty:
        return pd.DataFrame()

    requested = list(requested_tickers)
    if isinstance(raw_data.columns, pd.MultiIndex):
        level_0 = set(map(str, raw_data.columns.get_level_values(0)))
        level_1 = set(map(str, raw_data.columns.get_level_values(1)))
        if "Close" in level_0:
            close_prices = raw_data["Close"].copy()
        elif "Close" in level_1:
            close_prices = raw_data.xs("Close", axis=1, level=1).copy()
        elif "Adj Close" in level_0:
            close_prices = raw_data["Adj Close"].copy()
        elif "Adj Close" in level_1:
            close_prices = raw_data.xs("Adj Close", axis=1, level=1).copy()
        else:
            raise ValueError("Yahoo response does not contain a Close field.")
    else:
        if "Close" in raw_data.columns:
            close_prices = raw_data[["Close"]].copy()
        elif "Adj Close" in raw_data.columns:
            close_prices = raw_data[["Adj Close"]].copy()
        else:
            close_prices = raw_data.copy()

    if isinstance(close_prices, pd.Series):
        close_prices = close_prices.to_frame()
    if close_prices.shape[1] == 1 and close_prices.columns[0] in {"Close", "Adj Close"}:
        close_prices.columns = [requested[0]]

    close_prices.columns = [str(column) for column in close_prices.columns]
    close_prices = close_prices.loc[:, ~close_prices.columns.duplicated()]
    close_prices.index = pd.to_datetime(close_prices.index, errors="coerce")
    if getattr(close_prices.index, "tz", None) is not None:
        close_prices.index = close_prices.index.tz_localize(None)
    close_prices = close_prices.loc[~close_prices.index.isna()]
    close_prices = close_prices.loc[~close_prices.index.duplicated(keep="last")].sort_index()
    close_prices = close_prices.apply(pd.to_numeric, errors="coerce").where(lambda frame: frame > 0)
    return close_prices.reindex(columns=[ticker for ticker in requested if ticker in close_prices.columns])


def download_yahoo_prices(tickers: Iterable[str], start: str, end: Optional[str]) -> Tuple[pd.DataFrame, list[str]]:
    ticker_list = list(tickers)
    messages: list[str] = []
    batch_result = pd.DataFrame()

    for attempt in range(1, CONFIG.maximum_download_attempts + 1):
        try:
            raw_data = yf.download(
                ticker_list,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=20,
                group_by="column",
            )
            batch_result = normalize_yahoo_close(raw_data, ticker_list)
            if not batch_result.empty:
                break
        except Exception as exc:
            messages.append(f"Batch attempt {attempt} failed: {type(exc).__name__}: {exc}")
        if attempt < CONFIG.maximum_download_attempts:
            time.sleep(1.5 * attempt)

    missing_tickers = [
        ticker for ticker in ticker_list
        if ticker not in batch_result.columns or batch_result[ticker].notna().sum() == 0
    ]
    individual_frames = []
    for ticker in missing_tickers:
        try:
            raw_single = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=20,
            )
            normalized_single = normalize_yahoo_close(raw_single, [ticker])
            if ticker in normalized_single and normalized_single[ticker].notna().sum() > 0:
                individual_frames.append(normalized_single[[ticker]])
            else:
                messages.append(f"{ticker}: no usable observations returned.")
        except Exception as exc:
            messages.append(f"{ticker}: retry failed with {type(exc).__name__}: {exc}")

    if individual_frames:
        batch_result = pd.concat([batch_result, *individual_frames], axis=1)
        batch_result = batch_result.loc[:, ~batch_result.columns.duplicated(keep="last")]

    available = [ticker for ticker in ticker_list if ticker in batch_result.columns]
    return batch_result.reindex(columns=available), messages


def nearest_psd(matrix: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    array = np.asarray(matrix, dtype=float)
    symmetric = (array + array.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    repaired = eigenvectors @ np.diag(np.clip(eigenvalues, floor, None)) @ eigenvectors.T
    return (repaired + repaired.T) / 2.0


def generate_synthetic_prices(tickers: Iterable[str], start: str, end: Optional[str], seed: int) -> pd.DataFrame:
    ticker_list = list(tickers)
    if not ticker_list:
        raise ValueError("Synthetic generation requires at least one ticker.")
    end_timestamp = pd.Timestamp(end) - pd.Timedelta(days=1) if end else pd.Timestamp.today().normalize()
    dates = pd.date_range(start=start, end=end_timestamp, freq="B")
    rng = np.random.default_rng(seed)

    annual_volatility_map = {"SPY": 0.18, "TLT": 0.14, "GLD": 0.17, "EEM": 0.24, "HYG": 0.11}
    annual_return_map = {"SPY": 0.07, "TLT": 0.025, "GLD": 0.04, "EEM": 0.055, "HYG": 0.045}
    annual_volatility = np.array([annual_volatility_map.get(ticker, 0.18) for ticker in ticker_list])
    annual_return = np.array([annual_return_map.get(ticker, 0.05) for ticker in ticker_list])

    known_tickers = ["SPY", "TLT", "GLD", "EEM", "HYG"]
    known_correlation = pd.DataFrame(
        [
            [1.00, -0.22, 0.05, 0.74, 0.58],
            [-0.22, 1.00, 0.18, -0.18, 0.08],
            [0.05, 0.18, 1.00, 0.12, 0.03],
            [0.74, -0.18, 0.12, 1.00, 0.53],
            [0.58, 0.08, 0.03, 0.53, 1.00],
        ],
        index=known_tickers,
        columns=known_tickers,
    )
    correlation_frame = pd.DataFrame(0.20, index=ticker_list, columns=ticker_list, dtype=float)
    np.fill_diagonal(correlation_frame.values, 1.0)
    mapped_tickers = [ticker for ticker in ticker_list if ticker in known_correlation.index]
    if mapped_tickers:
        correlation_frame.loc[mapped_tickers, mapped_tickers] = known_correlation.loc[mapped_tickers, mapped_tickers]
    base_correlation = nearest_psd(correlation_frame.to_numpy())

    daily_covariance = (
        np.outer(annual_volatility, annual_volatility)
        * base_correlation
        / CONFIG.trading_days
    )
    normal_draws = rng.multivariate_normal(np.zeros(len(ticker_list)), daily_covariance, size=len(dates))
    chi_square = rng.chisquare(df=6.0, size=len(dates))
    innovations = normal_draws * np.sqrt((6.0 - 2.0) / chi_square)[:, None]
    simulated_returns = annual_return / CONFIG.trading_days + innovations

    crisis_overlays = {
        ("2008-09-15", "2008-11-20"): {"SPY": -0.0040, "TLT": 0.0010, "GLD": 0.0015, "EEM": -0.0050, "HYG": -0.0025},
        ("2020-02-19", "2020-03-23"): {"SPY": -0.0065, "TLT": 0.0005, "GLD": 0.0010, "EEM": -0.0075, "HYG": -0.0035},
        ("2022-01-03", "2022-10-12"): {"SPY": -0.0006, "TLT": -0.0010, "GLD": 0.0004, "EEM": -0.0008, "HYG": -0.0004},
    }
    for (window_start, window_end), overlay_map in crisis_overlays.items():
        mask = (dates >= pd.Timestamp(window_start)) & (dates <= pd.Timestamp(window_end))
        overlay = np.array([overlay_map.get(ticker, -0.0010) for ticker in ticker_list], dtype=float)
        simulated_returns[mask] += overlay

    simulated_returns = np.clip(simulated_returns, -0.35, 0.35)
    price_array = 100.0 * np.cumprod(1.0 + simulated_returns, axis=0)
    return pd.DataFrame(price_array, index=dates, columns=ticker_list)
''',
        "cell-06-data-functions",
    ),
    make_cell(
        "code",
        r'''
requested_tickers = PORTFOLIO["Ticker"].tolist()
raw_prices, download_messages = download_yahoo_prices(
    requested_tickers,
    CONFIG.data_start,
    CONFIG.data_end,
)

raw_status_rows = []
for ticker in requested_tickers:
    series = raw_prices[ticker] if ticker in raw_prices else pd.Series(dtype=float)
    non_missing = series.dropna()
    raw_status_rows.append(
        {
            "Ticker": ticker,
            "Raw observations": int(non_missing.size),
            "Raw missing rate": float(series.isna().mean()) if not series.empty else 1.0,
            "First observation": non_missing.index.min() if not non_missing.empty else pd.NaT,
            "Last observation": non_missing.index.max() if not non_missing.empty else pd.NaT,
        }
    )

usable_tickers = [
    ticker
    for ticker in requested_tickers
    if ticker in raw_prices and raw_prices[ticker].notna().sum() >= CONFIG.minimum_aligned_observations
]

required_live_ticker_count = len(requested_tickers) if CONFIG.require_complete_portfolio else 3
live_data_usable = len(usable_tickers) >= required_live_ticker_count
if live_data_usable:
    prices = raw_prices[usable_tickers].copy().ffill(limit=2).dropna(how="any")
    live_data_usable = len(prices) >= CONFIG.minimum_aligned_observations

if live_data_usable:
    DATA_MODE = "LIVE PUBLIC DATA"
    DATA_SOURCE = "Yahoo Finance auto-adjusted Close"
else:
    if not CONFIG.allow_synthetic_fallback:
        missing_live_tickers = sorted(set(requested_tickers) - set(usable_tickers))
        raise RuntimeError(
            "Live market data failed publication controls. "
            f"Missing or insufficient tickers: {missing_live_tickers or 'aligned history too short'}."
        )
    DATA_MODE = "SYNTHETIC FALLBACK"
    DATA_SOURCE = "Deterministic heavy-tailed synthetic demonstration"
    usable_tickers = requested_tickers.copy()
    prices = generate_synthetic_prices(
        usable_tickers,
        CONFIG.data_start,
        CONFIG.data_end,
        CONFIG.random_seed,
    )

IS_SYNTHETIC = DATA_MODE == "SYNTHETIC FALLBACK"
PUBLICATION_STATUS = (
    "RESEARCH OUTPUT — PUBLIC DATA"
    if not IS_SYNTHETIC
    else "DEMONSTRATION ONLY — DO NOT PRESENT AS EMPIRICAL"
)

active_portfolio_indexed = PORTFOLIO.set_index("Ticker").reindex(prices.columns).dropna(subset=["Weight"]).copy()
active_portfolio_indexed.index.name = "Ticker"
active_portfolio_indexed["Original Weight"] = active_portfolio_indexed["Weight"]
active_portfolio_indexed["Weight"] = active_portfolio_indexed["Weight"] / active_portfolio_indexed["Weight"].sum()
weights = active_portfolio_indexed["Weight"].reindex(prices.columns)
active_portfolio = active_portfolio_indexed.reset_index()

prices = prices.replace([np.inf, -np.inf], np.nan).dropna(how="any")
asset_returns = prices.pct_change(fill_method=None).dropna(how="any")
portfolio_returns = asset_returns.mul(weights, axis=1).sum(axis=1).rename("Portfolio")
portfolio_losses_usd = (-CONFIG.portfolio_value_usd * portfolio_returns).rename("Loss USD")

if not asset_returns.index.is_monotonic_increasing:
    raise RuntimeError("Return index is not monotonic after cleaning.")
if not np.isfinite(asset_returns.to_numpy()).all():
    raise RuntimeError("Non-finite returns remain after cleaning.")
if not np.isclose(weights.sum(), 1.0):
    raise RuntimeError("Active portfolio weights do not sum to 1.0.")
if CONFIG.require_complete_portfolio and set(prices.columns) != set(requested_tickers):
    raise RuntimeError("Complete-portfolio control failed: one or more configured holdings are absent.")
if len(asset_returns) < CONFIG.minimum_aligned_observations:
    raise RuntimeError("Aligned history remains too short even after fallback generation.")

status_table = pd.DataFrame(raw_status_rows).merge(
    active_portfolio[["Ticker", "Asset", "Asset Class", "Original Weight", "Weight"]],
    on="Ticker",
    how="left",
)
status_table["Status"] = np.where(status_table["Ticker"].isin(prices.columns), "Included", "Excluded")
status_table["Mode"] = DATA_MODE

banner_color = "#b91c1c" if IS_SYNTHETIC else "#166534"
display(
    Markdown(
        f"<div style='padding:12px;border-left:6px solid {banner_color};background:#f8fafc'>"
        f"<b>{DATA_MODE}</b><br>Source: {DATA_SOURCE}<br>"
        f"Report status: {PUBLICATION_STATUS}<br>"
        f"Aligned observations: {len(asset_returns):,} | "
        f"{asset_returns.index.min().date()} to {asset_returns.index.max().date()}</div>"
    )
)
if download_messages:
    display(Markdown("**Data messages:** " + " | ".join(download_messages[:8])))

display(
    status_table.style.format(
        {
            "Raw missing rate": "{:.2%}",
            "Original Weight": "{:.2%}",
            "Weight": "{:.2%}",
        },
        na_rep="—",
    )
)
''',
        "cell-07-data-pipeline",
    ),
    make_cell(
        "markdown",
        r'''
## Portfolio diagnostics

Annual return is geometric CAGR. Sharpe is the annualized arithmetic mean daily excess return divided by daily volatility, using a zero risk-free rate. The risk engine estimates one-day loss distributions from the most recent configured window.
''',
        "cell-08-diagnostics-intro",
    ),
    make_cell(
        "code",
        r'''
def annualized_return(return_series: pd.Series, periods_per_year: int = 252) -> float:
    clean = return_series.dropna()
    if clean.empty:
        return np.nan
    growth = float((1.0 + clean).prod())
    if growth <= 0:
        return np.nan
    return growth ** (periods_per_year / len(clean)) - 1.0


def maximum_drawdown(return_series: pd.Series) -> float:
    wealth = (1.0 + return_series.fillna(0.0)).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def return_statistics(return_frame: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    rows = []
    for column in return_frame.columns:
        series = return_frame[column].dropna()
        annual_return_value = annualized_return(series, periods_per_year)
        daily_volatility = float(series.std(ddof=1))
        annual_volatility = daily_volatility * np.sqrt(periods_per_year)
        sharpe_ratio = (
            float(series.mean() / daily_volatility * np.sqrt(periods_per_year))
            if daily_volatility > 0 else np.nan
        )
        rows.append(
            {
                "Series": column,
                "Annual return": annual_return_value,
                "Annual volatility": annual_volatility,
                "Sharpe (daily, rf=0)": sharpe_ratio,
                "Skew": float(stats.skew(series, bias=False)),
                "Excess kurtosis": float(stats.kurtosis(series, fisher=True, bias=False)),
                "Worst day": float(series.min()),
                "Maximum drawdown": maximum_drawdown(series),
            }
        )
    return pd.DataFrame(rows).set_index("Series")


combined_returns = pd.concat([asset_returns, portfolio_returns], axis=1)
performance_summary = return_statistics(combined_returns, CONFIG.trading_days)
display(
    performance_summary.style.format(
        {
            "Annual return": "{:.2%}",
            "Annual volatility": "{:.2%}",
            "Sharpe (daily, rf=0)": "{:.2f}",
            "Skew": "{:.2f}",
            "Excess kurtosis": "{:.2f}",
            "Worst day": "{:.2%}",
            "Maximum drawdown": "{:.2%}",
        }
    )
)

normalized_wealth = (1.0 + combined_returns).cumprod()
portfolio_wealth = normalized_wealth["Portfolio"]
portfolio_drawdown = portfolio_wealth / portfolio_wealth.cummax() - 1.0
rolling_volatility = portfolio_returns.rolling(63).std(ddof=1) * np.sqrt(CONFIG.trading_days)

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.65, 0.35],
    subplot_titles=("Growth of $1", "Portfolio drawdown"),
)
for column in normalized_wealth.columns:
    line_width = 3 if column == "Portfolio" else 1.3
    opacity = 1.0 if column == "Portfolio" else 0.65
    fig.add_trace(
        go.Scatter(x=normalized_wealth.index, y=normalized_wealth[column], name=column, line={"width": line_width}, opacity=opacity),
        row=1,
        col=1,
    )
fig.add_trace(
    go.Scatter(x=portfolio_drawdown.index, y=portfolio_drawdown, name="Drawdown", fill="tozeroy", line={"color": "#b91c1c"}),
    row=2,
    col=1,
)
fig.update_yaxes(title_text="Indexed wealth", row=1, col=1)
fig.update_yaxes(title_text="Drawdown", tickformat=".0%", row=2, col=1)
fig.update_layout(height=720, title="Portfolio history", template="plotly_white", legend_orientation="h")
fig.show()

fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
sns.heatmap(asset_returns.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, ax=axes[0])
axes[0].set_title("Daily return correlation")
rolling_volatility.plot(ax=axes[1], color="#1d4ed8", linewidth=1.8)
axes[1].set_title("63-day annualized portfolio volatility")
axes[1].set_ylabel("Annualized volatility")
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
plt.tight_layout()
plt.show()
''',
        "cell-09-diagnostics",
    ),
    make_cell(
        "markdown",
        r'''
## Current VaR and Expected Shortfall

Returns are gains and `loss = -return × portfolio value`. VaR and ES are positive loss magnitudes. Empirical VaR uses the higher order statistic; empirical ES allocates exactly the requested upper-tail probability mass, including fractional mass at a boundary observation when necessary. The models deliberately use different assumptions so their disagreement becomes a measure of model risk.
''',
        "cell-10-risk-intro",
    ),
    make_cell(
        "code",
        r'''
def empirical_tail_weights(losses: np.ndarray, confidence: float) -> np.ndarray:
    values = np.asarray(losses, dtype=float)
    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence must lie strictly between zero and one.")
    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]
    if finite_values.size == 0:
        raise ValueError("At least one finite loss is required.")

    tail_mass = (1.0 - confidence) * finite_values.size
    ordered_positions = np.argsort(finite_values, kind="mergesort")[::-1]
    full_observations = int(np.floor(tail_mass + 1e-12))
    fractional_mass = max(tail_mass - full_observations, 0.0)
    finite_mass = np.zeros(finite_values.size, dtype=float)
    if full_observations:
        finite_mass[ordered_positions[:full_observations]] = 1.0
    if fractional_mass > 1e-12 and full_observations < finite_values.size:
        finite_mass[ordered_positions[full_observations]] = fractional_mass
    if finite_mass.sum() <= 0.0:
        finite_mass[ordered_positions[0]] = 1.0

    weights = np.zeros(values.size, dtype=float)
    weights[np.flatnonzero(finite_mask)] = finite_mass / finite_mass.sum()
    return weights


def empirical_var_es(losses: np.ndarray, confidence: float) -> Tuple[float, float, int]:
    clean_losses = np.asarray(losses, dtype=float)
    clean_losses = clean_losses[np.isfinite(clean_losses)]
    if clean_losses.size < 30:
        raise ValueError("At least 30 finite losses are required.")
    var_value = float(np.quantile(clean_losses, confidence, method="higher"))
    tail_weights = empirical_tail_weights(clean_losses, confidence)
    es_value = float(np.dot(tail_weights, clean_losses))
    reported_var = max(var_value, 0.0)
    reported_es = max(es_value, reported_var, 0.0)
    return reported_var, reported_es, int(np.count_nonzero(tail_weights))


def ewma_covariance(return_frame: pd.DataFrame, decay: float) -> np.ndarray:
    values = return_frame.to_numpy(dtype=float)
    if values.shape[0] < 60:
        raise ValueError("EWMA covariance requires at least 60 observations.")
    covariance = np.atleast_2d(np.cov(values[:60], rowvar=False, ddof=1))
    for observation in values[60:]:
        covariance = decay * covariance + (1.0 - decay) * np.outer(observation, observation)
    return nearest_psd(covariance)


def ewma_variance_forecasts(return_series: pd.Series, decay: float) -> pd.Series:
    values = return_series.to_numpy(dtype=float)
    if len(values) < 61:
        raise ValueError("EWMA variance forecasts require at least 61 observations.")
    initial_size = 60
    initial_variance = max(float(np.var(values[:initial_size], ddof=1)), 1e-12)
    forecast_variance = np.full(len(values), np.nan, dtype=float)
    forecast_variance[initial_size] = initial_variance
    for index in range(initial_size + 1, len(values)):
        forecast_variance[index] = decay * forecast_variance[index - 1] + (1.0 - decay) * values[index - 1] ** 2
    return pd.Series(forecast_variance, index=return_series.index, name="EWMA variance forecast")


def filtered_residuals_and_next_sigma(return_series: pd.Series, decay: float) -> Tuple[np.ndarray, float]:
    variance_forecasts = ewma_variance_forecasts(return_series, decay)
    sigma_forecasts = np.sqrt(variance_forecasts.clip(lower=1e-12))
    standardized = (return_series / sigma_forecasts).replace([np.inf, -np.inf], np.nan).dropna()
    standardized = (standardized - standardized.mean()) / standardized.std(ddof=1)
    next_variance = decay * variance_forecasts.iloc[-1] + (1.0 - decay) * return_series.iloc[-1] ** 2
    return standardized.to_numpy(dtype=float), float(np.sqrt(max(next_variance, 1e-12)))


def fit_student_t(return_series: pd.Series) -> Tuple[float, float, float]:
    fitted_df, fitted_loc, fitted_scale = stats.t.fit(return_series.to_numpy(dtype=float), floc=0.0)
    if not np.isfinite([fitted_df, fitted_loc, fitted_scale]).all() or fitted_df <= 2.05 or fitted_scale <= 0:
        raise ValueError("Student-t fit is not numerically usable.")
    return float(fitted_df), float(fitted_loc), float(fitted_scale)


def student_t_var_es(
    confidence: float,
    degrees_of_freedom: float,
    location: float,
    scale: float,
    portfolio_value: float,
) -> Tuple[float, float]:
    tail_probability = 1.0 - confidence
    standardized_quantile = float(stats.t.ppf(tail_probability, degrees_of_freedom))
    return_quantile = location + scale * standardized_quantile
    density = float(stats.t.pdf(standardized_quantile, degrees_of_freedom))
    conditional_return = location - scale * (
        (degrees_of_freedom + standardized_quantile**2) / (degrees_of_freedom - 1.0)
    ) * density / tail_probability
    var_value = max(-portfolio_value * return_quantile, 0.0)
    es_value = max(-portfolio_value * conditional_return, var_value)
    return var_value, es_value


def evt_pot_var_es(
    standardized_losses: np.ndarray,
    next_sigma: float,
    confidence: float,
    portfolio_value: float,
    threshold_quantile: float,
) -> Tuple[float, float, Dict[str, float]]:
    clean = np.asarray(standardized_losses, dtype=float)
    clean = clean[np.isfinite(clean)]
    threshold = float(np.quantile(clean, threshold_quantile))
    excesses = clean[clean > threshold] - threshold
    if excesses.size < 50:
        raise ValueError(f"EVT requires at least 50 threshold exceedances; found {excesses.size}.")
    shape, _, scale = stats.genpareto.fit(excesses, floc=0.0)
    exceedance_probability = excesses.size / clean.size
    target_tail_probability = 1.0 - confidence
    if target_tail_probability >= exceedance_probability:
        raise ValueError("Requested confidence must lie beyond the EVT threshold.")
    ratio = exceedance_probability / target_tail_probability
    if abs(shape) < 1e-8:
        standardized_var = threshold + scale * np.log(ratio)
    else:
        standardized_var = threshold + (scale / shape) * (ratio**shape - 1.0)
    standardized_es = np.nan if shape >= 1.0 else (standardized_var + scale - shape * threshold) / (1.0 - shape)
    dollar_scale = portfolio_value * next_sigma
    var_value = max(float(standardized_var * dollar_scale), 0.0)
    es_value = float(standardized_es * dollar_scale) if np.isfinite(standardized_es) else np.nan
    if np.isfinite(es_value):
        es_value = max(es_value, var_value)
    diagnostics = {
        "Threshold": threshold,
        "Exceedances": int(excesses.size),
        "Shape": float(shape),
        "Scale": float(scale),
    }
    return var_value, es_value, diagnostics


def multivariate_t_simulation(
    covariance: np.ndarray,
    scenario_count: int,
    degrees_of_freedom: float,
    seed: int,
) -> np.ndarray:
    if degrees_of_freedom <= 2.0:
        raise ValueError("Multivariate Student-t simulation requires degrees of freedom above 2.")
    target_covariance = nearest_psd(covariance)
    scale_matrix = target_covariance * (degrees_of_freedom - 2.0) / degrees_of_freedom
    eigenvalues, eigenvectors = np.linalg.eigh(scale_matrix)
    square_root = eigenvectors @ np.diag(np.sqrt(np.clip(eigenvalues, 0.0, None)))
    rng = np.random.default_rng(seed)
    normals = rng.standard_normal((scenario_count, target_covariance.shape[0])) @ square_root.T
    chi_square_scaled = rng.chisquare(degrees_of_freedom, size=scenario_count) / degrees_of_freedom
    return normals / np.sqrt(chi_square_scaled)[:, None]
''',
        "cell-11-risk-functions",
    ),
    make_cell(
        "code",
        r'''
risk_window_size = min(CONFIG.current_risk_lookback, len(asset_returns))
current_asset_returns = asset_returns.iloc[-risk_window_size:].copy()
current_portfolio_returns = current_asset_returns.mul(weights, axis=1).sum(axis=1)
current_portfolio_losses = -CONFIG.portfolio_value_usd * current_portfolio_returns.to_numpy()

ledoit_wolf = LedoitWolf().fit(current_asset_returns.to_numpy())
current_covariance = nearest_psd(ledoit_wolf.covariance_)
weight_vector = weights.to_numpy(dtype=float)
portfolio_sigma = float(np.sqrt(weight_vector @ current_covariance @ weight_vector))
ewma_cov = ewma_covariance(current_asset_returns, CONFIG.ewma_lambda)
ewma_portfolio_sigma = float(np.sqrt(weight_vector @ ewma_cov @ weight_vector))
standardized_residuals, next_fhs_sigma = filtered_residuals_and_next_sigma(
    current_portfolio_returns,
    CONFIG.ewma_lambda,
)

try:
    t_degrees_of_freedom, t_location, t_scale = fit_student_t(current_portfolio_returns)
    t_fit_message = f"Student-t fitted df={t_degrees_of_freedom:.2f}"
except Exception as exc:
    t_degrees_of_freedom = 30.0
    t_location = 0.0
    t_scale = portfolio_sigma * np.sqrt((t_degrees_of_freedom - 2.0) / t_degrees_of_freedom)
    t_fit_message = f"Student-t fallback used: {type(exc).__name__}: {exc}"

mc_degrees_of_freedom = float(np.clip(t_degrees_of_freedom, 3.0, 30.0))
simulated_asset_returns = multivariate_t_simulation(
    current_covariance,
    CONFIG.monte_carlo_scenarios,
    mc_degrees_of_freedom,
    CONFIG.random_seed,
)
simulated_portfolio_losses = -CONFIG.portfolio_value_usd * (simulated_asset_returns @ weight_vector)

rng = np.random.default_rng(CONFIG.random_seed + 1)
fhs_draws = rng.choice(standardized_residuals, size=CONFIG.monte_carlo_scenarios, replace=True)
fhs_losses = -CONFIG.portfolio_value_usd * next_fhs_sigma * fhs_draws

model_rows = []
evt_diagnostics_by_confidence: Dict[float, Dict[str, float]] = {}
for confidence in CONFIG.confidence_levels:
    z_score = float(stats.norm.ppf(confidence))
    normal_tail_multiplier = float(stats.norm.pdf(z_score) / (1.0 - confidence))

    historical_var, historical_es, historical_tail_count = empirical_var_es(current_portfolio_losses, confidence)
    gaussian_var = CONFIG.portfolio_value_usd * z_score * portfolio_sigma
    gaussian_es = CONFIG.portfolio_value_usd * normal_tail_multiplier * portfolio_sigma
    student_var, student_es = student_t_var_es(
        confidence,
        t_degrees_of_freedom,
        t_location,
        t_scale,
        CONFIG.portfolio_value_usd,
    )
    ewma_var = CONFIG.portfolio_value_usd * z_score * ewma_portfolio_sigma
    ewma_es = CONFIG.portfolio_value_usd * normal_tail_multiplier * ewma_portfolio_sigma
    _, _, fhs_source_tail_count = empirical_var_es(-standardized_residuals, confidence)
    fhs_var, fhs_es, fhs_tail_count = empirical_var_es(fhs_losses, confidence)
    mc_var, mc_es, mc_tail_count = empirical_var_es(simulated_portfolio_losses, confidence)

    model_rows.extend(
        [
            {"Model": "Historical Simulation", "Confidence": confidence, "VaR USD": historical_var, "ES USD": historical_es, "Empirical tail observations": historical_tail_count, "Simulation tail scenarios": np.nan, "EVT threshold exceedances": np.nan, "Assumption": "Empirical one-day losses"},
            {"Model": "Gaussian / Ledoit-Wolf", "Confidence": confidence, "VaR USD": gaussian_var, "ES USD": gaussian_es, "Empirical tail observations": np.nan, "Simulation tail scenarios": np.nan, "EVT threshold exceedances": np.nan, "Assumption": "Normal, zero drift, shrunk covariance"},
            {"Model": "Student-t Portfolio", "Confidence": confidence, "VaR USD": student_var, "ES USD": student_es, "Empirical tail observations": np.nan, "Simulation tail scenarios": np.nan, "EVT threshold exceedances": np.nan, "Assumption": f"Fitted t, df={t_degrees_of_freedom:.1f}"},
            {"Model": "EWMA Gaussian", "Confidence": confidence, "VaR USD": ewma_var, "ES USD": ewma_es, "Empirical tail observations": np.nan, "Simulation tail scenarios": np.nan, "EVT threshold exceedances": np.nan, "Assumption": f"RiskMetrics lambda={CONFIG.ewma_lambda:.2f}"},
            {"Model": "Filtered Historical Simulation", "Confidence": confidence, "VaR USD": fhs_var, "ES USD": fhs_es, "Empirical tail observations": fhs_source_tail_count, "Simulation tail scenarios": fhs_tail_count, "EVT threshold exceedances": np.nan, "Assumption": "EWMA-filtered residual bootstrap"},
            {"Model": "Multivariate-t Monte Carlo", "Confidence": confidence, "VaR USD": mc_var, "ES USD": mc_es, "Empirical tail observations": np.nan, "Simulation tail scenarios": mc_tail_count, "EVT threshold exceedances": np.nan, "Assumption": f"{CONFIG.monte_carlo_scenarios:,} scenarios, df={mc_degrees_of_freedom:.1f}"},
        ]
    )

    try:
        evt_var, evt_es, evt_diagnostics = evt_pot_var_es(
            -standardized_residuals,
            next_fhs_sigma,
            confidence,
            CONFIG.portfolio_value_usd,
            CONFIG.evt_threshold_quantile,
        )
        evt_diagnostics_by_confidence[confidence] = evt_diagnostics
        model_rows.append(
            {"Model": "EVT Peaks Over Threshold", "Confidence": confidence, "VaR USD": evt_var, "ES USD": evt_es, "Empirical tail observations": np.nan, "Simulation tail scenarios": np.nan, "EVT threshold exceedances": evt_diagnostics["Exceedances"], "Assumption": f"GPD above {CONFIG.evt_threshold_quantile:.0%} threshold"}
        )
    except Exception as exc:
        model_rows.append(
            {"Model": "EVT Peaks Over Threshold", "Confidence": confidence, "VaR USD": np.nan, "ES USD": np.nan, "Empirical tail observations": np.nan, "Simulation tail scenarios": np.nan, "EVT threshold exceedances": np.nan, "Assumption": f"Unavailable: {type(exc).__name__}: {exc}"}
        )

risk_model_comparison = pd.DataFrame(model_rows)
risk_model_comparison["VaR % NAV"] = risk_model_comparison["VaR USD"] / CONFIG.portfolio_value_usd
risk_model_comparison["ES % NAV"] = risk_model_comparison["ES USD"] / CONFIG.portfolio_value_usd

for confidence in CONFIG.confidence_levels:
    level_rows = risk_model_comparison.loc[np.isclose(risk_model_comparison["Confidence"], confidence)].dropna(subset=["VaR USD", "ES USD"])
    if not (level_rows["ES USD"] >= level_rows["VaR USD"] - 1e-8).all():
        raise RuntimeError(f"ES/VaR monotonicity failed at confidence {confidence}.")

display(Markdown(f"**Risk lookback:** {risk_window_size:,} sessions. {t_fit_message}."))
display(
    risk_model_comparison.style.format(
        {
            "Confidence": "{:.1%}",
            "VaR USD": "${:,.0f}",
            "ES USD": "${:,.0f}",
            "VaR % NAV": "{:.2%}",
            "ES % NAV": "{:.2%}",
            "Empirical tail observations": "{:.0f}",
            "Simulation tail scenarios": "{:.0f}",
            "EVT threshold exceedances": "{:.0f}",
        },
        na_rep="—",
    )
)

confidence_to_plot = 0.99
model_slice = risk_model_comparison.loc[np.isclose(risk_model_comparison["Confidence"], confidence_to_plot)].dropna(subset=["VaR USD", "ES USD"])
loss_percent = current_portfolio_losses / CONFIG.portfolio_value_usd
historical_99 = model_slice.loc[model_slice["Model"] == "Historical Simulation"].iloc[0]

fig, axes = plt.subplots(1, 2, figsize=(17, 6))
sns.histplot(loss_percent, bins=70, stat="density", color="#60a5fa", alpha=0.55, ax=axes[0])
loss_grid = np.linspace(loss_percent.min(), loss_percent.max(), 500)
axes[0].plot(loss_grid, stats.norm.pdf(loss_grid, loc=0.0, scale=portfolio_sigma), color="#111827", linewidth=2, label="Normal density")
axes[0].axvline(historical_99["VaR % NAV"], color="#dc2626", linestyle="--", linewidth=2, label="Historical 99% VaR")
axes[0].axvline(historical_99["ES % NAV"], color="#7f1d1d", linestyle=":", linewidth=2.4, label="Historical 99% ES")
axes[0].axvspan(historical_99["VaR % NAV"], loss_grid.max(), color="#ef4444", alpha=0.10)
axes[0].set_title("One-day portfolio loss distribution")
axes[0].set_xlabel("Loss as % of NAV")
axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1%}"))
axes[0].legend()

comparison_melt = model_slice.melt(id_vars="Model", value_vars=["VaR % NAV", "ES % NAV"], var_name="Measure", value_name="Loss")
sns.barplot(data=comparison_melt, y="Model", x="Loss", hue="Measure", palette=["#2563eb", "#dc2626"], ax=axes[1])
axes[1].set_title("99% model comparison")
axes[1].set_xlabel("Loss as % of NAV")
axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1%}"))
axes[1].set_ylabel("")
plt.tight_layout()
plt.show()

if evt_diagnostics_by_confidence:
    evt_info = evt_diagnostics_by_confidence[max(evt_diagnostics_by_confidence)]
    standardized_losses = -standardized_residuals
    evt_threshold = evt_info["Threshold"]
    excesses = np.sort(standardized_losses[standardized_losses > evt_threshold] - evt_threshold)
    empirical_survival = 1.0 - np.arange(1, len(excesses) + 1) / (len(excesses) + 1.0)
    fitted_survival = stats.genpareto.sf(excesses, evt_info["Shape"], loc=0.0, scale=evt_info["Scale"])
    plt.figure(figsize=(9, 5))
    plt.semilogy(excesses, empirical_survival, marker="o", linestyle="", alpha=0.65, label="Empirical")
    plt.semilogy(excesses, fitted_survival, linewidth=2.2, label="Fitted GPD")
    plt.title("EVT exceedance survival diagnostic")
    plt.xlabel("Standardized loss above threshold")
    plt.ylabel("Survival probability (log scale)")
    plt.legend()
    plt.tight_layout()
    plt.show()
''',
        "cell-12-current-risk",
    ),
    make_cell(
        "markdown",
        r'''
## Additive risk attribution and conditional tail-correlation diagnostic

Gaussian component VaR uses Euler allocation and sums exactly to portfolio VaR. Historical component ES allocates the same exact tail probability mass across holdings; negative components are retained because they represent genuine hedging behavior. The conditional Pearson matrices are exploratory diagnostics—not copula tail-dependence coefficients—and conditioning on portfolio losses creates selection effects.
''',
        "cell-13-attribution-intro",
    ),
    make_cell(
        "code",
        r'''
attribution_confidence = 0.99
attribution_z = float(stats.norm.ppf(attribution_confidence))
covariance_times_weights = current_covariance @ weight_vector
marginal_var_usd = CONFIG.portfolio_value_usd * attribution_z * covariance_times_weights / portfolio_sigma
component_var_usd = weight_vector * marginal_var_usd
standalone_var_usd = CONFIG.portfolio_value_usd * attribution_z * np.abs(weight_vector) * np.sqrt(np.diag(current_covariance))

historical_var_usd, historical_es_usd, _ = empirical_var_es(current_portfolio_losses, attribution_confidence)
tail_weights = empirical_tail_weights(current_portfolio_losses, attribution_confidence)
tail_mask = tail_weights > 0.0
asset_loss_matrix = -CONFIG.portfolio_value_usd * current_asset_returns.to_numpy() * weight_vector
component_es_usd = (asset_loss_matrix * tail_weights[:, None]).sum(axis=0)
if historical_es_usd == 0.0 and component_es_usd.sum() < 0.0:
    component_es_usd = np.zeros_like(component_es_usd)

if not np.isclose(component_var_usd.sum(), CONFIG.portfolio_value_usd * attribution_z * portfolio_sigma, rtol=1e-6):
    raise RuntimeError("Gaussian component VaR does not reconcile to portfolio VaR.")
if not np.isclose(component_es_usd.sum(), historical_es_usd, rtol=1e-6):
    raise RuntimeError("Historical component ES does not reconcile to portfolio ES.")

component_risk = pd.DataFrame(
    {
        "Ticker": current_asset_returns.columns,
        "Weight": weight_vector,
        "Standalone VaR USD": standalone_var_usd,
        "Marginal VaR USD": marginal_var_usd,
        "Component VaR USD": component_var_usd,
        "Component VaR % NAV": component_var_usd / CONFIG.portfolio_value_usd,
        "Historical Component ES USD": component_es_usd,
        "Historical Component ES % NAV": component_es_usd / CONFIG.portfolio_value_usd,
    }
).set_index("Ticker")

display(
    component_risk.style.format(
        {
            "Weight": "{:.1%}",
            "Standalone VaR USD": "${:,.0f}",
            "Marginal VaR USD": "${:,.0f}",
            "Component VaR USD": "${:,.0f}",
            "Component VaR % NAV": "{:.2%}",
            "Historical Component ES USD": "${:,.0f}",
            "Historical Component ES % NAV": "{:.2%}",
        }
    )
)

contribution_plot = component_risk[["Component VaR USD", "Historical Component ES USD"]].sort_values("Historical Component ES USD")
contribution_plot.plot(kind="barh", figsize=(11, 5.5), color=["#2563eb", "#dc2626"])
plt.axvline(0, color="#111827", linewidth=1)
plt.title("99% additive risk contributions")
plt.xlabel("U.S. dollars")
plt.ylabel("")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

tail_weights_95 = empirical_tail_weights(current_portfolio_losses, 0.95)
tail_dates_95 = tail_weights_95 > 0.0
normal_correlation = current_asset_returns.corr()
tail_correlation = current_asset_returns.loc[tail_dates_95].corr()
correlation_change = tail_correlation - normal_correlation

fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
for axis, matrix, title in [
    (axes[0], normal_correlation, f"Latest {risk_window_size:,} sessions"),
    (axes[1], tail_correlation, f"Portfolio 95% loss tail ({int(tail_dates_95.sum())} sessions)"),
    (axes[2], correlation_change, "Tail minus normal"),
]:
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        vmin=-1 if axis is not axes[2] else None,
        vmax=1 if axis is not axes[2] else None,
        ax=axis,
    )
    axis.set_title(title)
plt.tight_layout()
plt.show()

worst_day_count = 10
worst_dates = portfolio_losses_usd.nlargest(worst_day_count).index
worst_day_contributions = (-CONFIG.portfolio_value_usd * asset_returns.loc[worst_dates].mul(weights, axis=1)).copy()
worst_day_contributions.insert(0, "Portfolio loss USD", portfolio_losses_usd.loc[worst_dates])
display(Markdown("**Largest historical one-day losses and holding-level contributions**"))
display(worst_day_contributions.style.format("${:,.0f}"))
''',
        "cell-14-attribution",
    ),
    make_cell(
        "markdown",
        r'''
## Out-of-sample VaR validation

Every forecast for date *t* uses data ending at *t−1*. The notebook backtests Historical Simulation, rolling Gaussian, EWMA Gaussian, and EWMA Filtered Historical Simulation at 99% confidence using a 500-session estimation window.
''',
        "cell-15-backtest-intro",
    ),
    make_cell(
        "code",
        r'''
def safe_bernoulli_log_likelihood(successes: int, trials: int, probability: float) -> float:
    clipped_probability = float(np.clip(probability, 1e-12, 1.0 - 1e-12))
    failures = trials - successes
    return float(xlogy(successes, clipped_probability) + xlogy(failures, 1.0 - clipped_probability))


def kupiec_test(exceptions: np.ndarray, confidence: float) -> Tuple[float, float]:
    exception_array = np.asarray(exceptions, dtype=int)
    observations = int(exception_array.size)
    exception_count = int(exception_array.sum())
    if observations == 0:
        return np.nan, np.nan
    null_probability = 1.0 - confidence
    observed_probability = exception_count / observations
    null_log_likelihood = safe_bernoulli_log_likelihood(exception_count, observations, null_probability)
    alternative_log_likelihood = safe_bernoulli_log_likelihood(exception_count, observations, observed_probability)
    statistic = max(0.0, -2.0 * (null_log_likelihood - alternative_log_likelihood))
    return statistic, float(stats.chi2.sf(statistic, df=1))


def christoffersen_independence_test(exceptions: np.ndarray) -> Tuple[float, float]:
    exception_array = np.asarray(exceptions, dtype=int)
    if exception_array.size < 2:
        return np.nan, np.nan
    previous = exception_array[:-1]
    current = exception_array[1:]
    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))

    total_transitions = n00 + n01 + n10 + n11
    probability = (n01 + n11) / total_transitions if total_transitions else 0.0
    probability_01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    probability_11 = n11 / (n10 + n11) if (n10 + n11) else 0.0

    independent_log_likelihood = (
        xlogy(n01 + n11, np.clip(probability, 1e-12, 1 - 1e-12))
        + xlogy(n00 + n10, np.clip(1 - probability, 1e-12, 1 - 1e-12))
    )
    markov_log_likelihood = (
        xlogy(n01, np.clip(probability_01, 1e-12, 1 - 1e-12))
        + xlogy(n00, np.clip(1 - probability_01, 1e-12, 1 - 1e-12))
        + xlogy(n11, np.clip(probability_11, 1e-12, 1 - 1e-12))
        + xlogy(n10, np.clip(1 - probability_11, 1e-12, 1 - 1e-12))
    )
    statistic = max(0.0, float(-2.0 * (independent_log_likelihood - markov_log_likelihood)))
    return statistic, float(stats.chi2.sf(statistic, df=1))


def rolling_tail_mean(values: np.ndarray, confidence: float) -> float:
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return np.nan
    return float(np.dot(empirical_tail_weights(finite_values, confidence), finite_values))


def build_var_backtest(return_series: pd.Series, confidence: float, window: int, decay: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if len(return_series) <= window + 60:
        raise ValueError("Insufficient history for the selected backtest window.")

    realized_loss = -CONFIG.portfolio_value_usd * return_series
    lagged_losses = realized_loss.shift(1)
    historical_var = lagged_losses.rolling(window).quantile(confidence, interpolation="higher")
    historical_es = lagged_losses.rolling(window).apply(lambda values: rolling_tail_mean(values, confidence), raw=True)

    lagged_returns = return_series.shift(1)
    rolling_sigma = lagged_returns.rolling(window).std(ddof=1)
    z_score = float(stats.norm.ppf(confidence))
    normal_es_multiplier = float(stats.norm.pdf(z_score) / (1.0 - confidence))
    gaussian_var = CONFIG.portfolio_value_usd * z_score * rolling_sigma
    gaussian_es = CONFIG.portfolio_value_usd * normal_es_multiplier * rolling_sigma

    ewma_variance = ewma_variance_forecasts(return_series, decay)
    ewma_sigma = np.sqrt(ewma_variance.clip(lower=1e-12))
    ewma_var = CONFIG.portfolio_value_usd * z_score * ewma_sigma
    ewma_es = CONFIG.portfolio_value_usd * normal_es_multiplier * ewma_sigma

    standardized_returns = return_series / ewma_sigma
    lagged_standardized_returns = standardized_returns.shift(1)
    lagged_standardized_losses = -lagged_standardized_returns
    residual_mean = lagged_standardized_returns.rolling(window).mean()
    residual_std = lagged_standardized_returns.rolling(window).std(ddof=1).clip(lower=1e-12)
    raw_fhs_var = lagged_standardized_losses.rolling(window).quantile(confidence, interpolation="higher")
    raw_fhs_es = lagged_standardized_losses.rolling(window).apply(
        lambda values: rolling_tail_mean(values, confidence), raw=True
    )
    fhs_standardized_var = (raw_fhs_var + residual_mean) / residual_std
    fhs_standardized_es = (raw_fhs_es + residual_mean) / residual_std
    fhs_var = CONFIG.portfolio_value_usd * ewma_sigma * fhs_standardized_var
    fhs_es = CONFIG.portfolio_value_usd * ewma_sigma * fhs_standardized_es

    forecasts = pd.DataFrame(
        {
            "Realized Loss USD": realized_loss,
            "Historical Simulation VaR": historical_var,
            "Historical Simulation ES": historical_es,
            "Rolling Gaussian VaR": gaussian_var,
            "Rolling Gaussian ES": gaussian_es,
            "EWMA Gaussian VaR": ewma_var,
            "EWMA Gaussian ES": ewma_es,
            "Filtered Historical Simulation VaR": fhs_var,
            "Filtered Historical Simulation ES": fhs_es,
        }
    ).dropna()

    model_prefixes = ["Historical Simulation", "Rolling Gaussian", "EWMA Gaussian", "Filtered Historical Simulation"]
    diagnostic_rows = []
    for model in model_prefixes:
        var_forecast = forecasts[f"{model} VaR"]
        es_forecast = forecasts[f"{model} ES"]
        exceptions = (forecasts["Realized Loss USD"] > var_forecast).astype(int)
        kupiec_stat, kupiec_p = kupiec_test(exceptions.to_numpy(), confidence)
        independence_stat, independence_p = christoffersen_independence_test(exceptions.to_numpy())
        conditional_stat = kupiec_stat + independence_stat if np.isfinite(kupiec_stat) and np.isfinite(independence_stat) else np.nan
        conditional_p = float(stats.chi2.sf(conditional_stat, df=2)) if np.isfinite(conditional_stat) else np.nan
        exception_count = int(exceptions.sum())
        expected_exceptions = len(exceptions) * (1.0 - confidence)
        exception_losses = forecasts.loc[exceptions.astype(bool), "Realized Loss USD"]
        exception_vars = var_forecast.loc[exceptions.astype(bool)]
        mean_breach = float((exception_losses - exception_vars).mean()) if exception_count else 0.0
        recent_exceptions = int(exceptions.iloc[-250:].sum())
        traffic_light = "Green" if recent_exceptions <= 4 else "Yellow" if recent_exceptions <= 9 else "Red"
        status = "PASS" if kupiec_p >= 0.05 and (np.isnan(independence_p) or independence_p >= 0.05) else "REVIEW"
        diagnostic_rows.append(
            {
                "Model": model,
                "OOS days": len(exceptions),
                "Expected exceptions": expected_exceptions,
                "Actual exceptions": exception_count,
                "Exception rate": exception_count / len(exceptions),
                "Kupiec p-value": kupiec_p,
                "Independence p-value": independence_p,
                "Conditional coverage p-value": conditional_p,
                "Mean breach severity USD": mean_breach,
                "Average VaR USD": float(var_forecast.mean()),
                "Average ES USD": float(es_forecast.mean()),
                "Last-250 traffic light": traffic_light,
                "Status": status,
            }
        )

    return forecasts, pd.DataFrame(diagnostic_rows).set_index("Model")
''',
        "cell-16-backtest-functions",
    ),
    make_cell(
        "code",
        r'''
backtest_confidence = 0.99
backtest_forecasts, backtest_diagnostics = build_var_backtest(
    portfolio_returns,
    backtest_confidence,
    CONFIG.backtest_window,
    CONFIG.ewma_lambda,
)

display(
    backtest_diagnostics.style.format(
        {
            "Expected exceptions": "{:.1f}",
            "Exception rate": "{:.2%}",
            "Kupiec p-value": "{:.3f}",
            "Independence p-value": "{:.3f}",
            "Conditional coverage p-value": "{:.3f}",
            "Mean breach severity USD": "${:,.0f}",
            "Average VaR USD": "${:,.0f}",
            "Average ES USD": "${:,.0f}",
        }
    )
)

model_for_chart = "Filtered Historical Simulation"
chart_frame = backtest_forecasts.iloc[-min(1_250, len(backtest_forecasts)):].copy()
exception_mask = chart_frame["Realized Loss USD"] > chart_frame[f"{model_for_chart} VaR"]

fig = go.Figure()
fig.add_trace(go.Scatter(x=chart_frame.index, y=chart_frame["Realized Loss USD"], name="Realized loss", line={"color": "#64748b", "width": 1.1}))
fig.add_trace(go.Scatter(x=chart_frame.index, y=chart_frame[f"{model_for_chart} VaR"], name="99% VaR", line={"color": "#dc2626", "width": 2}))
fig.add_trace(go.Scatter(x=chart_frame.index, y=chart_frame[f"{model_for_chart} ES"], name="99% ES", line={"color": "#7f1d1d", "width": 1.8, "dash": "dot"}))
fig.add_trace(
    go.Scatter(
        x=chart_frame.index[exception_mask],
        y=chart_frame.loc[exception_mask, "Realized Loss USD"],
        name="VaR exception",
        mode="markers",
        marker={"color": "#f59e0b", "size": 8, "symbol": "x"},
    )
)
fig.update_layout(
    title=f"{model_for_chart}: one-day 99% VaR backtest",
    xaxis_title="Date",
    yaxis_title="Loss / risk forecast (USD)",
    template="plotly_white",
    height=570,
    legend_orientation="h",
)
fig.show()

monthly_exceptions = exception_mask.groupby(exception_mask.index.to_period("M")).sum()
monthly_exceptions.index = monthly_exceptions.index.astype(str)
px.bar(
    monthly_exceptions.tail(60),
    title="Monthly VaR exception counts — most recent 60 months",
    labels={"value": "Exceptions", "index": "Month"},
    color_discrete_sequence=["#f59e0b"],
).update_layout(showlegend=False, template="plotly_white", height=420).show()
''',
        "cell-17-backtest",
    ),
    make_cell(
        "markdown",
        r'''
## Historical, hypothetical, covariance, and reverse stress tests

Historical scenarios apply each asset's return from the close immediately before the scenario start through the scenario end to today's static dollar holdings. Hypothetical scenarios are editable assumptions—not forecasts. Correlation-breakdown and reverse-stress results are model-based diagnostics. Multi-day stress losses are compared with one-day VaR only as a severity reference, not as a horizon-matched probability statement.
''',
        "cell-18-stress-intro",
    ),
    make_cell(
        "code",
        r'''
def historical_window_shock(
    price_frame: pd.DataFrame,
    start: str,
    end: str,
) -> Optional[Tuple[pd.Series, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    start_timestamp = pd.Timestamp(start)
    end_timestamp = pd.Timestamp(end)
    if start_timestamp > end_timestamp:
        raise ValueError("Historical scenario start must not follow its end.")

    clean_prices = price_frame.sort_index().replace([np.inf, -np.inf], np.nan).dropna(how="any")
    baseline_history = clean_prices.loc[clean_prices.index < start_timestamp]
    scenario_window = clean_prices.loc[
        (clean_prices.index >= start_timestamp) & (clean_prices.index <= end_timestamp)
    ]
    if baseline_history.empty or scenario_window.empty:
        return None

    baseline_date = baseline_history.index[-1]
    effective_start = scenario_window.index[0]
    effective_end = scenario_window.index[-1]
    asset_shock = scenario_window.iloc[-1] / baseline_history.iloc[-1] - 1.0
    return asset_shock, baseline_date, effective_start, effective_end


def worst_rolling_asset_shock(
    return_frame: pd.DataFrame,
    price_frame: pd.DataFrame,
    horizon: int,
) -> Tuple[pd.Series, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    compounded = (1.0 + return_frame).rolling(horizon).apply(np.prod, raw=True) - 1.0
    portfolio_window_returns = compounded.mul(weights, axis=1).sum(axis=1).dropna()
    worst_end = portfolio_window_returns.idxmin()
    worst_end_position = return_frame.index.get_loc(worst_end)
    worst_start = return_frame.index[worst_end_position - horizon + 1]
    price_start_position = price_frame.index.get_loc(worst_start)
    if price_start_position == 0:
        raise RuntimeError("No baseline close exists for the selected worst rolling window.")
    baseline_date = price_frame.index[price_start_position - 1]
    return compounded.loc[worst_end], baseline_date, worst_start, worst_end


historical_rows = []
historical_shock_rows = []
skipped_scenarios = []

for scenario_name, (scenario_start, scenario_end) in HISTORICAL_SCENARIOS.items():
    scenario_result = historical_window_shock(prices, scenario_start, scenario_end)
    if scenario_result is None:
        skipped_scenarios.append(scenario_name)
        continue
    asset_shock, baseline_date, effective_start, effective_end = scenario_result
    contributions = CONFIG.portfolio_value_usd * weights * asset_shock
    portfolio_pnl = float(contributions.sum())
    historical_rows.append(
        {
            "Scenario": scenario_name,
            "Baseline close": baseline_date.date(),
            "Start": effective_start.date(),
            "End": effective_end.date(),
            "Portfolio P&L %": portfolio_pnl / CONFIG.portfolio_value_usd,
            "Portfolio P&L USD": portfolio_pnl,
            "Worst contributor": contributions.idxmin(),
            "Best / least-bad contributor": contributions.idxmax(),
            "Loss / one-day current 99% HS VaR": max(-portfolio_pnl, 0.0) / historical_var_usd if historical_var_usd > 0.0 else np.nan,
        }
    )
    historical_shock_rows.append(pd.Series(asset_shock, name=scenario_name))

for horizon in (1, 5, 20):
    asset_shock, baseline_date, effective_start, effective_end = worst_rolling_asset_shock(asset_returns, prices, horizon)
    contributions = CONFIG.portfolio_value_usd * weights * asset_shock
    portfolio_pnl = float(contributions.sum())
    scenario_name = f"Worst observed {horizon}-session window"
    historical_rows.append(
        {
            "Scenario": scenario_name,
            "Baseline close": baseline_date.date(),
            "Start": effective_start.date(),
            "End": effective_end.date(),
            "Portfolio P&L %": portfolio_pnl / CONFIG.portfolio_value_usd,
            "Portfolio P&L USD": portfolio_pnl,
            "Worst contributor": contributions.idxmin(),
            "Best / least-bad contributor": contributions.idxmax(),
            "Loss / one-day current 99% HS VaR": max(-portfolio_pnl, 0.0) / historical_var_usd if historical_var_usd > 0.0 else np.nan,
        }
    )
    historical_shock_rows.append(pd.Series(asset_shock, name=scenario_name))

historical_stress_results = pd.DataFrame(historical_rows).set_index("Scenario").sort_values("Portfolio P&L USD")
historical_stress_shocks = pd.DataFrame(historical_shock_rows).reindex(columns=prices.columns)

display(
    historical_stress_results.style.format(
        {
            "Portfolio P&L %": "{:.2%}",
            "Portfolio P&L USD": "${:,.0f}",
            "Loss / one-day current 99% HS VaR": "{:.1f}×",
        }
    )
)
if skipped_scenarios:
    display(Markdown("**Skipped historical scenarios:** " + ", ".join(skipped_scenarios)))

plt.figure(figsize=(12, max(5, 0.55 * len(historical_stress_shocks))))
sns.heatmap(historical_stress_shocks, annot=True, fmt=".1%", cmap="RdYlGn", center=0, cbar_kws={"label": "Asset return"})
plt.title("Historical scenario asset shocks")
plt.xlabel("")
plt.ylabel("")
plt.tight_layout()
plt.show()
''',
        "cell-19-historical-stress",
    ),
    make_cell(
        "code",
        r'''
active_hypothetical_shocks = HYPOTHETICAL_SHOCKS.reindex(columns=prices.columns)
if active_hypothetical_shocks.isna().any().any():
    missing_mapping = active_hypothetical_shocks.columns[active_hypothetical_shocks.isna().any()].tolist()
    raise ValueError(f"Hypothetical shock mapping is missing for: {missing_mapping}")

hypothetical_contributions = active_hypothetical_shocks.mul(weights, axis=1) * CONFIG.portfolio_value_usd
hypothetical_portfolio_pnl = hypothetical_contributions.sum(axis=1)
largest_adverse_sleeve_share = (
    hypothetical_contributions.clip(upper=0).abs().max(axis=1)
    / hypothetical_contributions.clip(upper=0).abs().sum(axis=1).replace(0, np.nan)
).where(hypothetical_portfolio_pnl < 0.0)
hypothetical_stress_results = pd.DataFrame(
    {
        "Portfolio P&L %": active_hypothetical_shocks.mul(weights, axis=1).sum(axis=1),
        "Portfolio P&L USD": hypothetical_portfolio_pnl,
        "Worst contributor": hypothetical_contributions.idxmin(axis=1),
        "Largest adverse sleeve share": largest_adverse_sleeve_share,
    }
).sort_values("Portfolio P&L USD")

display(
    hypothetical_stress_results.style.format(
        {
            "Portfolio P&L %": "{:.2%}",
            "Portfolio P&L USD": "${:,.0f}",
            "Largest adverse sleeve share": "{:.1%}",
        }
    )
)

fig, axes = plt.subplots(1, 2, figsize=(17, 5.8), gridspec_kw={"width_ratios": [1.4, 1]})
sns.heatmap(active_hypothetical_shocks, annot=True, fmt=".0%", cmap="RdYlGn", center=0, ax=axes[0], cbar_kws={"label": "Assumed asset shock"})
axes[0].set_title("Editable hypothetical shock matrix")
axes[0].set_xlabel("")
axes[0].set_ylabel("")
scenario_colors = ["#b91c1c" if value < 0 else "#15803d" for value in hypothetical_stress_results["Portfolio P&L %"]]
axes[1].barh(hypothetical_stress_results.index, hypothetical_stress_results["Portfolio P&L %"], color=scenario_colors)
if historical_var_usd > 0.0:
    axes[1].axvline(-historical_var_usd / CONFIG.portfolio_value_usd, color="#7f1d1d", linestyle="--", label="Current 99% HS VaR")
axes[1].set_title("Portfolio scenario P&L")
axes[1].set_xlabel("P&L as % of NAV")
axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
if historical_var_usd > 0.0:
    axes[1].legend()
plt.tight_layout()
plt.show()

worst_hypothetical_scenario = hypothetical_stress_results.index[0]
worst_contribution = hypothetical_contributions.loc[worst_hypothetical_scenario].sort_values()
fig = go.Figure(
    go.Bar(
        x=worst_contribution.index,
        y=worst_contribution.values,
        marker_color=["#b91c1c" if value < 0 else "#15803d" for value in worst_contribution.values],
        text=[f"${value:,.0f}" for value in worst_contribution.values],
        textposition="outside",
    )
)
fig.update_layout(
    title=f"Contribution to worst hypothetical scenario: {worst_hypothetical_scenario}",
    xaxis_title="Holding",
    yaxis_title="P&L (USD)",
    template="plotly_white",
    height=480,
)
fig.show()

base_standard_deviation = np.sqrt(np.diag(current_covariance))
base_correlation = current_covariance / np.outer(base_standard_deviation, base_standard_deviation)
correlation_blend = 0.60
stressed_correlation = (1.0 - correlation_blend) * base_correlation + correlation_blend * np.ones_like(base_correlation)
stressed_standard_deviation = 1.50 * base_standard_deviation
stressed_covariance = nearest_psd(np.outer(stressed_standard_deviation, stressed_standard_deviation) * stressed_correlation)
stressed_sigma = float(np.sqrt(weight_vector @ stressed_covariance @ weight_vector))
stress_z = float(stats.norm.ppf(0.99))
stress_es_multiplier = float(stats.norm.pdf(stress_z) / 0.01)

covariance_stress_results = pd.DataFrame(
    [
        {"State": "Current Ledoit-Wolf", "Daily volatility": portfolio_sigma, "99% Gaussian VaR USD": CONFIG.portfolio_value_usd * stress_z * portfolio_sigma, "99% Gaussian ES USD": CONFIG.portfolio_value_usd * stress_es_multiplier * portfolio_sigma},
        {"State": "Vol +50%, correlations toward 1", "Daily volatility": stressed_sigma, "99% Gaussian VaR USD": CONFIG.portfolio_value_usd * stress_z * stressed_sigma, "99% Gaussian ES USD": CONFIG.portfolio_value_usd * stress_es_multiplier * stressed_sigma},
    ]
).set_index("State")
display(Markdown("**Covariance-breakdown stress**"))
display(
    covariance_stress_results.style.format(
        {
            "Daily volatility": "{:.2%}",
            "99% Gaussian VaR USD": "${:,.0f}",
            "99% Gaussian ES USD": "${:,.0f}",
        }
    )
)

target_reverse_stress_loss = 0.10
covariance_weight_vector = current_covariance @ weight_vector
portfolio_variance = float(weight_vector @ covariance_weight_vector)
reverse_stress_shocks = -target_reverse_stress_loss * covariance_weight_vector / portfolio_variance
reverse_stress_severity_sigma = target_reverse_stress_loss / portfolio_sigma
reverse_stress_table = pd.DataFrame(
    {
        "Minimum-Mahalanobis shock": reverse_stress_shocks,
        "P&L contribution": weights.to_numpy() * reverse_stress_shocks,
    },
    index=prices.columns,
)
if not np.isclose(reverse_stress_table["P&L contribution"].sum(), -target_reverse_stress_loss, atol=1e-10):
    raise RuntimeError("Reverse-stress contributions do not reconcile to the target loss.")

display(
    Markdown(
        f"**Reverse stress:** minimum-covariance-distance shock producing a "
        f"{target_reverse_stress_loss:.0%} one-day loss. Model severity: "
        f"**{reverse_stress_severity_sigma:.1f} daily portfolio standard deviations**."
    )
)
display(reverse_stress_table.style.format("{:.2%}"))
reverse_stress_table["Minimum-Mahalanobis shock"].sort_values().plot(kind="barh", color="#7c3aed", figsize=(9, 4.5))
plt.axvline(0, color="#111827", linewidth=1)
plt.title("Reverse-stress asset shocks")
plt.xlabel("One-day asset return shock")
plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
plt.tight_layout()
plt.show()
''',
        "cell-20-other-stress",
    ),
    make_cell(
        "markdown",
        r'''
## Optional FRED market-stress context

These keyless FRED CSV calls add VIX, Treasury-curve, and high-yield-spread context. Individual-series failures do not interrupt the core portfolio-risk engine.
''',
        "cell-21-fred-intro",
    ),
    make_cell(
        "code",
        r'''
FRED_SERIES = {
    "VIXCLS": "VIX close",
    "DGS10": "10-year Treasury yield (%)",
    "DGS2": "2-year Treasury yield (%)",
    "BAMLH0A0HYM2": "High-yield option-adjusted spread (%)",
}


def fetch_fred_csv(series_id: str, start: str, end: Optional[str], attempts: int = 1) -> pd.Series:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    parameters = {"id": series_id, "cosd": start}
    if end:
        parameters["coed"] = end
    last_error: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                url,
                params=parameters,
                headers={"User-Agent": "ColabVaRRiskEngine/1.3 educational-research"},
                timeout=(4, 10),
            )
            response.raise_for_status()
            if "text/csv" not in response.headers.get("content-type", "") and not response.text.startswith("observation_date"):
                raise ValueError("FRED returned an unexpected response type.")
            frame = pd.read_csv(StringIO(response.text), na_values=[".", "NA", ""])
            if frame.shape[1] < 2:
                raise ValueError("FRED response does not contain a value column.")
            frame.iloc[:, 0] = pd.to_datetime(frame.iloc[:, 0], errors="coerce")
            frame = frame.dropna(subset=[frame.columns[0]]).set_index(frame.columns[0])
            series = pd.to_numeric(frame.iloc[:, 0], errors="coerce").rename(series_id).dropna()
            if series.empty:
                raise ValueError("FRED series is empty after parsing.")
            return series
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(attempt)
    raise RuntimeError(f"Unable to load {series_id}: {last_error}")


fred_frames = []
fred_messages = []
fred_errors = {}
for series_id in FRED_SERIES:
    try:
        fred_frames.append(fetch_fred_csv(series_id, CONFIG.data_start, CONFIG.data_end))
    except Exception as exc:
        fred_messages.append(str(exc))
        fred_errors[series_id] = f"{type(exc).__name__}: {str(exc)[:240]}"

fred_data = pd.concat(fred_frames, axis=1).sort_index() if fred_frames else pd.DataFrame()
FRED_LOADED_SERIES = sorted(set(FRED_SERIES).intersection(fred_data.columns))
FRED_MISSING_SERIES = sorted(set(FRED_SERIES).difference(FRED_LOADED_SERIES))
FRED_STATUS = (
    "SUCCESS"
    if not FRED_MISSING_SERIES
    else "PARTIAL"
    if FRED_LOADED_SERIES
    else "UNAVAILABLE"
)
if not fred_data.empty:
    curve_inputs = {"DGS10", "DGS2"}
    if curve_inputs.issubset(fred_data.columns):
        fred_data["10Y minus 2Y (bp)"] = (fred_data["DGS10"] - fred_data["DGS2"]) * 100.0
    else:
        missing_curve_inputs = sorted(curve_inputs.difference(fred_data.columns))
        fred_messages.append("Treasury slope skipped; unavailable inputs: " + ", ".join(missing_curve_inputs))

    display(Markdown(f"Loaded FRED series through **{fred_data.dropna(how='all').index.max().date()}**."))
    valuation_timestamp = pd.Timestamp(asset_returns.index.max())
    recent_fred = fred_data.loc[max(fred_data.index.min(), valuation_timestamp - pd.DateOffset(years=10)):valuation_timestamp]
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("VIX", "10Y–2Y Treasury slope", "U.S. high-yield OAS"),
    )
    if "VIXCLS" in recent_fred:
        fig.add_trace(go.Scatter(x=recent_fred.index, y=recent_fred["VIXCLS"], name="VIX", line={"color": "#7c3aed"}), row=1, col=1)
    if "10Y minus 2Y (bp)" in recent_fred:
        fig.add_trace(go.Scatter(x=recent_fred.index, y=recent_fred["10Y minus 2Y (bp)"], name="10Y–2Y", line={"color": "#2563eb"}), row=2, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color="#64748b", row=2, col=1)
    if "BAMLH0A0HYM2" in recent_fred:
        fig.add_trace(go.Scatter(x=recent_fred.index, y=recent_fred["BAMLH0A0HYM2"], name="HY OAS", line={"color": "#dc2626"}), row=3, col=1)
    fig.update_yaxes(title_text="Index", row=1, col=1)
    fig.update_yaxes(title_text="Basis points", row=2, col=1)
    fig.update_yaxes(title_text="Percent", row=3, col=1)
    fig.update_layout(height=760, title="Macro-financial stress context", template="plotly_white", showlegend=False)
    fig.show()
loaded_label = ", ".join(FRED_LOADED_SERIES) if FRED_LOADED_SERIES else "none"
missing_label = ", ".join(FRED_MISSING_SERIES) if FRED_MISSING_SERIES else "none"
display(
    Markdown(
        f"**Optional FRED status: {FRED_STATUS}.** Loaded: {loaded_label}. "
        f"Unavailable: {missing_label}. Portfolio-risk calculations are unaffected."
    )
)
''',
        "cell-22-fred",
    ),
    make_cell(
        "markdown",
        r'''
## Executive risk report and controlled exports

This final executable cell consolidates current risk, validation, concentration, and stress findings. Eligible live-data runs export the principal tables, three publication charts, an executive summary, package/configuration manifest, clean-price hash, and structured JSON metadata inside a ZIP archive. The configuration is reproducible and the input vintage is hash-auditable, but Yahoo may revise historical adjusted prices; a hash alone does not recreate a later-unavailable vendor vintage.
''',
        "cell-23-report-intro",
    ),
    make_cell(
        "code",
        r'''
historical_99_row = risk_model_comparison.loc[
    (risk_model_comparison["Model"] == "Historical Simulation")
    & np.isclose(risk_model_comparison["Confidence"], 0.99)
].iloc[0]

worst_historical_name = historical_stress_results["Portfolio P&L USD"].idxmin()
worst_historical_pnl = float(historical_stress_results.loc[worst_historical_name, "Portfolio P&L USD"])
worst_hypothetical_name = hypothetical_stress_results["Portfolio P&L USD"].idxmin()
worst_hypothetical_pnl = float(hypothetical_stress_results.loc[worst_hypothetical_name, "Portfolio P&L USD"])
largest_es_contributor = component_risk["Historical Component ES USD"].idxmax()
off_diagonal_mask = ~np.eye(len(normal_correlation), dtype=bool)
average_correlation = normal_correlation.where(off_diagonal_mask).stack().mean()
average_tail_correlation = tail_correlation.where(off_diagonal_mask).stack().mean()

executive_summary = pd.DataFrame(
    [
        {"Metric": "Publication status", "Value": PUBLICATION_STATUS},
        {"Metric": "Data mode", "Value": DATA_MODE},
        {"Metric": "Valuation date", "Value": str(asset_returns.index.max().date())},
        {"Metric": "Portfolio value", "Value": f"${CONFIG.portfolio_value_usd:,.0f}"},
        {"Metric": "Aligned observations", "Value": f"{len(asset_returns):,}"},
        {"Metric": "Annualized volatility", "Value": f"{performance_summary.loc['Portfolio', 'Annual volatility']:.2%}"},
        {"Metric": "Maximum drawdown", "Value": f"{performance_summary.loc['Portfolio', 'Maximum drawdown']:.2%}"},
        {"Metric": "Worst daily return", "Value": f"{portfolio_returns.min():.2%}"},
        {"Metric": "Historical 99% VaR", "Value": f"${historical_99_row['VaR USD']:,.0f} ({historical_99_row['VaR % NAV']:.2%})"},
        {"Metric": "Historical 99% ES", "Value": f"${historical_99_row['ES USD']:,.0f} ({historical_99_row['ES % NAV']:.2%})"},
        {"Metric": "Largest 99% ES contributor", "Value": largest_es_contributor},
        {"Metric": "Worst historical scenario", "Value": f"{worst_historical_name}: ${worst_historical_pnl:,.0f}"},
        {"Metric": "Worst hypothetical scenario", "Value": f"{worst_hypothetical_name}: ${worst_hypothetical_pnl:,.0f}"},
    ]
)
display(executive_summary.style.hide(axis="index"))

calibration_passes = int((backtest_diagnostics["Kupiec p-value"] >= 0.05).sum())
independence_passes = int((backtest_diagnostics["Independence p-value"] >= 0.05).sum())
model_risk_scorecard = pd.DataFrame(
    [
        {"Check": "Data coverage", "Result": f"{len(asset_returns):,} aligned sessions; {len(prices.columns)} assets", "Status": "PASS" if not IS_SYNTHETIC else "WARNING"},
        {"Check": "VaR calibration", "Result": f"{calibration_passes}/{len(backtest_diagnostics)} models pass Kupiec at 5%", "Status": "PASS" if calibration_passes == len(backtest_diagnostics) else "REVIEW"},
        {"Check": "Exception independence", "Result": f"{independence_passes}/{len(backtest_diagnostics)} models pass at 5%", "Status": "PASS" if independence_passes == len(backtest_diagnostics) else "REVIEW"},
        {"Check": "Historical ES tail sample", "Result": f"{int(tail_mask.sum())} observations at 99%", "Status": "PASS" if int(tail_mask.sum()) >= 30 else "WARNING"},
        {"Check": "Largest ES contributor", "Result": largest_es_contributor, "Status": "INFORMATION"},
        {"Check": "Worst stress loss", "Result": f"{min(worst_historical_pnl, worst_hypothetical_pnl) / CONFIG.portfolio_value_usd:.2%} of NAV", "Status": "INFORMATION"},
        {"Check": "Conditional tail correlation", "Result": f"Unconditional Pearson average {average_correlation:.2f} → conditional {average_tail_correlation:.2f}", "Status": "INFORMATION"},
        {"Check": "Optional macro context", "Result": f"FRED {FRED_STATUS.lower()}; loaded {len(FRED_LOADED_SERIES)}/{len(FRED_SERIES)} series", "Status": "PASS" if FRED_STATUS == "SUCCESS" else "DISCLOSURE"},
        {"Check": "Public-data limitation", "Result": "Adjusted daily ETF closes; static linear holdings", "Status": "DISCLOSURE"},
    ]
).set_index("Check")
display(model_risk_scorecard)

installed_versions = {row["Package"]: row["Version"] for row in version_rows}
price_hasher = hashlib.sha256()
price_hasher.update("|".join(map(str, prices.columns)).encode("utf-8"))
price_hasher.update(pd.util.hash_pandas_object(prices, index=True).to_numpy().tobytes())
run_metadata = {
    "model_version": MODEL_VERSION,
    "run_timestamp_utc": RUN_TIMESTAMP_UTC,
    "run_id": RUN_ID,
    "python_version": platform.python_version(),
    "packages": installed_versions,
    "configuration": asdict(CONFIG),
    "portfolio": active_portfolio.to_dict(orient="records"),
    "data": {
        "mode": DATA_MODE,
        "source": DATA_SOURCE,
        "publication_status": PUBLICATION_STATUS,
        "actual_start": str(asset_returns.index.min().date()),
        "valuation_date": str(asset_returns.index.max().date()),
        "aligned_return_observations": int(len(asset_returns)),
        "active_tickers": prices.columns.tolist(),
        "clean_price_sha256": price_hasher.hexdigest(),
    },
    "optional_data": {
        "fred_status": FRED_STATUS,
        "loaded_series": FRED_LOADED_SERIES,
        "missing_series": FRED_MISSING_SERIES,
        "errors": fred_errors,
    },
}
run_manifest = pd.DataFrame(
    [
        {
            "Field": key,
            "Value": json.dumps(value, sort_keys=True, default=str) if isinstance(value, (dict, list, tuple)) else str(value),
        }
        for key, value in run_metadata.items()
    ]
)

export_tables = {
    "executive_summary.csv": executive_summary,
    "run_manifest.csv": run_manifest,
    "data_quality.csv": status_table,
    "performance_summary.csv": performance_summary.reset_index(),
    "risk_model_comparison.csv": risk_model_comparison,
    "component_risk.csv": component_risk.reset_index(),
    "var_backtest_diagnostics.csv": backtest_diagnostics.reset_index(),
    "historical_stress_results.csv": historical_stress_results.reset_index(),
    "historical_stress_shocks.csv": historical_stress_shocks.reset_index(names="Scenario"),
    "hypothetical_stress_results.csv": hypothetical_stress_results.reset_index(names="Scenario"),
    "hypothetical_shocks.csv": active_hypothetical_shocks.reset_index(names="Scenario"),
    "covariance_stress.csv": covariance_stress_results.reset_index(),
    "reverse_stress.csv": reverse_stress_table.reset_index(names="Ticker"),
    "model_risk_scorecard.csv": model_risk_scorecard.reset_index(),
}

export_allowed = not IS_SYNTHETIC or CONFIG.allow_synthetic_exports
if not export_allowed:
    display(Markdown("**Exports blocked:** synthetic demonstration results are not eligible for publication. Set `allow_synthetic_exports=True` only for explicitly labeled demo artifacts."))
else:
    output_stem = "var_es_stress_synthetic_demo" if IS_SYNTHETIC else "var_es_stress_outputs"
    export_directory = Path.cwd() / output_stem
    export_directory.mkdir(parents=True, exist_ok=True)
    written_output_paths = []
    for file_name, table in export_tables.items():
        output_path = export_directory / file_name
        table.to_csv(output_path, index=False, float_format="%.10g")
        written_output_paths.append(output_path)

    metadata_path = export_directory / "run_metadata.json"
    metadata_path.write_text(json.dumps(run_metadata, indent=2, sort_keys=True, default=str), encoding="utf-8")
    written_output_paths.append(metadata_path)

    hero_model_slice = risk_model_comparison.loc[
        np.isclose(risk_model_comparison["Confidence"], 0.99)
    ].dropna(subset=["VaR % NAV", "ES % NAV"]).sort_values("ES % NAV")
    figure, axis = plt.subplots(figsize=(12, 7))
    positions = np.arange(len(hero_model_slice))
    axis.barh(positions - 0.18, hero_model_slice["VaR % NAV"], height=0.34, color="#2563eb", label="99% VaR")
    axis.barh(positions + 0.18, hero_model_slice["ES % NAV"], height=0.34, color="#dc2626", label="99% Expected Shortfall")
    axis.set_yticks(positions, hero_model_slice["Model"])
    axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1%}"))
    axis.set_xlabel("One-day loss as % of NAV")
    axis.set_title("Model risk: one-day 99% VaR and Expected Shortfall")
    axis.legend(loc="lower right")
    figure.tight_layout()
    model_chart_path = export_directory / "01_risk_model_comparison.png"
    figure.savefig(model_chart_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    written_output_paths.append(model_chart_path)

    hero_backtest = backtest_forecasts.iloc[-min(1_250, len(backtest_forecasts)):].copy()
    hero_model_name = "Filtered Historical Simulation"
    hero_exceptions = hero_backtest["Realized Loss USD"] > hero_backtest[f"{hero_model_name} VaR"]
    figure, axis = plt.subplots(figsize=(14, 6.5))
    axis.plot(hero_backtest.index, hero_backtest["Realized Loss USD"] / CONFIG.portfolio_value_usd, color="#94a3b8", linewidth=0.9, label="Realized loss")
    axis.plot(hero_backtest.index, hero_backtest[f"{hero_model_name} VaR"] / CONFIG.portfolio_value_usd, color="#dc2626", linewidth=1.8, label="99% VaR")
    axis.plot(hero_backtest.index, hero_backtest[f"{hero_model_name} ES"] / CONFIG.portfolio_value_usd, color="#7f1d1d", linewidth=1.5, linestyle=":", label="99% ES")
    axis.scatter(hero_backtest.index[hero_exceptions], hero_backtest.loc[hero_exceptions, "Realized Loss USD"] / CONFIG.portfolio_value_usd, color="#f59e0b", marker="x", s=38, label="VaR exception", zorder=4)
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1%}"))
    axis.set_ylabel("Loss / forecast as % of NAV")
    axis.set_title("Filtered Historical Simulation: exceptions cluster in stress regimes")
    axis.legend(ncol=4, loc="upper center")
    figure.tight_layout()
    backtest_chart_path = export_directory / "02_fhs_var_backtest.png"
    figure.savefig(backtest_chart_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    written_output_paths.append(backtest_chart_path)

    historical_plot = historical_stress_results[["Portfolio P&L %"]].copy()
    historical_plot["Type"] = "Historical replay"
    hypothetical_plot = hypothetical_stress_results[["Portfolio P&L %"]].copy()
    hypothetical_plot["Type"] = "Hypothetical"
    combined_stress_plot = pd.concat([historical_plot, hypothetical_plot]).sort_values("Portfolio P&L %")
    colors = combined_stress_plot["Type"].map({"Historical replay": "#7c3aed", "Hypothetical": "#0891b2"})
    figure, axis = plt.subplots(figsize=(12, 8))
    axis.barh(combined_stress_plot.index, combined_stress_plot["Portfolio P&L %"], color=colors)
    axis.axvline(0.0, color="#111827", linewidth=1.0)
    axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    axis.set_xlabel("Portfolio P&L as % of NAV")
    axis.set_title("Stress severity across historical and hypothetical scenarios")
    handles = [
        Line2D([0], [0], color="#7c3aed", linewidth=8, label="Historical replay"),
        Line2D([0], [0], color="#0891b2", linewidth=8, label="Hypothetical"),
    ]
    axis.legend(handles=handles, loc="lower right")
    figure.tight_layout()
    stress_chart_path = export_directory / "03_stress_scenarios.png"
    figure.savefig(stress_chart_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    written_output_paths.append(stress_chart_path)

    zip_path = Path.cwd() / f"{output_stem}.zip"
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for output_path in sorted(written_output_paths, key=lambda path: path.name):
            archive.write(output_path, arcname=output_path.name)

    print(f"Exported {len(export_tables)} tables, run metadata, and 3 publication charts to {zip_path.name}")
    display(Markdown(f"[Download `{zip_path.name}`]({zip_path.name})"))
''',
        "cell-24-report",
    ),
    make_cell(
        "markdown",
        r'''
## Summary

The notebook created a configuration-reproducible, data-vintage-auditable one-day market-risk engine with seven VaR/ES methodologies, additive risk attribution, conditional tail-correlation diagnostics, no-look-ahead exception testing, historical and hypothetical stress replay, covariance-breakdown analysis, reverse stress, optional FRED context, publication controls, and downloadable audit metadata. Historical adjusted prices can be revised by the provider, and the clean-price hash identifies—but cannot reconstruct—a prior vendor vintage. Public adjusted ETF data, static linear positions, clustered VaR exceptions, and limited EVT tail observations make this a research implementation rather than a validated regulatory capital or live trading system.

- **Resume bullet:** Built an auditable Python market-risk research engine comparing Historical, parametric, EWMA/FHS, Monte Carlo, and EVT VaR/Expected Shortfall models, with Kupiec–Christoffersen validation, additive tail-risk attribution, crisis replay, reverse stress testing, and controlled risk-report exports.
''',
        "cell-25-summary",
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "colab": {
            "name": "var_expected_shortfall_stress_engine.ipynb",
            "provenance": [],
            "toc_visible": True,
        },
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

output_path = Path(__file__).with_name("var_expected_shortfall_stress_engine.ipynb")
output_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Created {output_path} with {len(cells)} cells.")
