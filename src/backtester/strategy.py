"""Moving average crossover strategy."""

import pandas as pd

from backtester.metrics import to_daily_rate


def sma_crossover(
    prices: pd.Series,
    fast: int = 50,
    slow: int = 200,
    cost_bps: float = 0.0,
    cash_rate: pd.Series | None = None,
) -> pd.DataFrame:
    """Moving average crossover backtest: invested if SMA(fast) > SMA(slow), in cash otherwise.

    Parameters
    ----------
    prices : close prices (ideally adjusted), indexed by date.
    fast, slow : moving average windows, in days.
    cost_bps : cost per trade in basis points (1 bp = 0.01%) of the traded
        notional. Fully entering or exiting costs `cost_bps`.
    cash_rate : annual interest rate earned while in cash (0.05 = 5%), indexed
        by date (e.g. T-bill yields). If None, cash earns nothing.

    Returns a DataFrame with one row per day and the columns:
    price, sma_fast, sma_slow, signal, position, asset_ret, cash_rate, cash_ret,
    strategy_ret. `cash_rate` is the annual rate applied on each day, which is
    also the right risk-free rate for that day's Sharpe ratio.
    """
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")

    df = pd.DataFrame({"price": prices})
    df["sma_fast"] = df["price"].rolling(fast).mean()
    df["sma_slow"] = df["price"].rolling(slow).mean()

    # Signal computed with the close of day t (NaN > NaN is False -> 0 at the start).
    df["signal"] = (df["sma_fast"] > df["sma_slow"]).astype(int)

    # Key to avoiding look-ahead: today's position is YESTERDAY's signal.
    df["position"] = df["signal"].shift(1)

    df["asset_ret"] = df["price"].pct_change()

    # Cash interest. The rate known at the close of t-1 is the one earned during t
    # (same look-ahead logic as the signal). Days without a quote (e.g. bond-market
    # holidays) keep the last known rate.
    if cash_rate is None:
        df["cash_rate"] = 0.0
    else:
        df["cash_rate"] = cash_rate.reindex(df.index).ffill().shift(1)
    df["cash_ret"] = to_daily_rate(df["cash_rate"])

    # How much the position changes each day: 1 = enter or exit, 0 = nothing.
    trades = df["position"].diff().abs()
    df["strategy_ret"] = (
        df["position"] * df["asset_ret"]
        + (1 - df["position"]) * df["cash_ret"]
        - trades * cost_bps / 10_000
    )

    # Start on the first day whose position is based on a complete slow SMA.
    # This way strategy and buy & hold are compared over exactly the same period.
    ready = df["sma_slow"].shift(1).notna()
    return df[ready]
