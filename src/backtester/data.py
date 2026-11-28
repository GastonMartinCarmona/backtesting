"""Descarga y caché de precios históricos."""

import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf

# Carpeta data/ en la raíz del repo: src/backtester/data.py -> parents[2] = raíz
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_prices(
    ticker: str = "SPY",
    start: str = "2010-01-01",
    cache_dir: Path = DATA_DIR,
    refresh: bool = False,
) -> pd.Series:
    """Devuelve los precios de cierre ajustados (dividendos y splits) de `ticker`.

    La primera llamada descarga de Yahoo Finance y guarda un CSV en `cache_dir`.
    Las siguientes leen el CSV. Usa `refresh=True` para forzar una nueva descarga.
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


def _download(ticker: str, start: str) -> pd.DataFrame:
    # yfinance aún usa APIs de pandas obsoletas: silenciamos solo sus avisos.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module="yfinance")
        df = yf.download(
            ticker,
            start=start,
            auto_adjust=True,  # Close ya incluye dividendos y splits
            progress=False,
            multi_level_index=False,
        )
    if df.empty:
        raise ValueError(f"No se han descargado datos para {ticker!r}")
    return df
