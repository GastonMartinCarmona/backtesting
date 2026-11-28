"""Moving average crossover strategy."""

import pandas as pd


def sma_crossover(
    prices: pd.Series,
    fast: int = 50,
    slow: int = 200,
    cost_bps: float = 0.0,
) -> pd.DataFrame:
    """Moving average crossover backtest: invested if SMA(fast) > SMA(slow), in cash otherwise.

    Parameters
    ----------
    prices : close prices (ideally adjusted), indexed by date.
    fast, slow : moving average windows, in days.
    cost_bps : cost per trade in basis points (1 bp = 0.01%) of the traded
        notional. Fully entering or exiting costs `cost_bps`.

    Returns a DataFrame with one row per day and the columns:
    price, sma_fast, sma_slow, signal, position, asset_ret, strategy_ret.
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

    # How much the position changes each day: 1 = enter or exit, 0 = nothing.
    trades = df["position"].diff().abs()
    df["strategy_ret"] = df["position"] * df["asset_ret"] - trades * cost_bps / 10_000

    # Start on the first day whose position is based on a complete slow SMA.
    # This way strategy and buy & hold are compared over exactly the same period.
    ready = df["sma_slow"].shift(1).notna()
    return df[ready]
