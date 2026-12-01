"""Download and caching of historical prices."""

import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf

# data/ folder at the repo root: src/backtester/data.py -> parents[2] = root
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_prices(
    ticker: str = "SPY",
    start: str = "2010-01-01",
    cache_dir: Path = DATA_DIR,
    refresh: bool = False,
) -> pd.Series:
    """Return the adjusted close prices (dividends and splits) of `ticker`.

    The first call downloads from Yahoo Finance and saves a CSV in `cache_dir`.
    Later calls read the CSV. Use `refresh=True` to force a new download.
    """
    cache_file = Path(cache_dir) / f"{ticker}_{start}.csv"

    if cache_file.exists() and not refresh:
        df = pd.read_csv(cache_file, index_col="Date", parse_dates=True)
    else:
        df = _download(ticker, start)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_file)

    prices = df["Close"].dropna()
    prices.name = ticker
    return prices


def load_risk_free_rate(start: str = "2010-01-01", **kwargs) -> pd.Series:
    """Annual yield of 13-week US Treasury bills (^IRX) as a decimal (0.05 = 5%).

    Yahoo quotes ^IRX in percent, on a discount-yield basis. At these rate levels
    the difference from the effective yield is negligible, so we use it as is.
    """
    rate = load_prices("^IRX", start=start, **kwargs) / 100
    rate.name = "risk_free"
    return rate


def _download(ticker: str, start: str) -> pd.DataFrame:
    # yfinance still uses deprecated pandas APIs: silence only its warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module="yfinance")
        df = yf.download(
            ticker,
            start=start,
            auto_adjust=True,  # Close already includes dividends and splits
            progress=False,
            multi_level_index=False,
        )
    if df.empty:
        raise ValueError(f"No data downloaded for {ticker!r}")
    return df
