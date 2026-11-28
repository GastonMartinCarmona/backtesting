"""Return and risk metrics computed from daily returns."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    """Growth of `initial` capital with all returns reinvested."""
    return initial * (1 + returns).cumprod()


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound Annual Growth Rate."""
    total_growth = (1 + returns).prod()
    years = len(returns) / periods_per_year
    return total_growth ** (1 / years) - 1


def annual_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualized standard deviation of returns."""
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(
    returns: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualized Sharpe ratio.

    `risk_free` is the ANNUAL risk-free rate (e.g. 0.02 = 2%); it is converted
    to a compounded daily rate before being subtracted.
    """
    rf_daily = (1 + risk_free) ** (1 / periods_per_year) - 1
    excess = returns - rf_daily
    std = excess.std()
    # With constant returns the std "should" be 0, but floating-point rounding
    # gives ~1e-19. Comparing with == 0 is not enough: use a tolerance.
    if np.isnan(std) or std < 1e-12:
        return np.nan
    return excess.mean() / std * np.sqrt(periods_per_year)


def drawdown(returns: pd.Series) -> pd.Series:
    """Decline of the equity curve from its running peak (values <= 0)."""
    equity = equity_curve(returns)
    # The initial capital (1.0) also counts as a previous peak.
    running_peak = equity.cummax().clip(lower=1.0)
    return equity / running_peak - 1


def max_drawdown(returns: pd.Series) -> float:
    """Worst drawdown of the period, as a negative number (-0.34 = -34%)."""
    return drawdown(returns).min()


def annual_returns(returns: pd.Series) -> pd.Series:
    """Compounded return of each calendar year."""
    return (1 + returns).groupby(returns.index.year).prod() - 1


def summary(returns: pd.Series, risk_free: float = 0.0) -> pd.Series:
    """Summary table with the main metrics."""
    return pd.Series(
        {
            "CAGR": cagr(returns),
            "Annual volatility": annual_volatility(returns),
            "Sharpe": sharpe_ratio(returns, risk_free),
            "Max drawdown": max_drawdown(returns),
        },
        name=returns.name,
    )
