"""Métricas de rentabilidad y riesgo a partir de retornos diarios."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    """Evolución del capital invirtiendo `initial` y reinvirtiendo todo."""
    return initial * (1 + returns).cumprod()


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Rentabilidad anual compuesta (Compound Annual Growth Rate)."""
    total_growth = (1 + returns).prod()
    years = len(returns) / periods_per_year
    return total_growth ** (1 / years) - 1


def annual_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Desviación típica anualizada de los retornos."""
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(
    returns: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Ratio de Sharpe anualizado.

    `risk_free` es el tipo libre de riesgo ANUAL (p. ej. 0.02 = 2 %); se convierte
    a tipo diario compuesto antes de restarlo.
    """
    rf_daily = (1 + risk_free) ** (1 / periods_per_year) - 1
    excess = returns - rf_daily
    std = excess.std()
    # Con retornos constantes la std "debería" ser 0, pero por redondeo de coma
    # flotante sale ~1e-19. Comparar con == 0 no basta: usamos una tolerancia.
    if np.isnan(std) or std < 1e-12:
        return np.nan
    return excess.mean() / std * np.sqrt(periods_per_year)


def drawdown(returns: pd.Series) -> pd.Series:
    """Caída de la curva de capital respecto a su máximo previo (valores <= 0)."""
    equity = equity_curve(returns)
    # El capital inicial (1.0) también cuenta como máximo previo.
    running_peak = equity.cummax().clip(lower=1.0)
    return equity / running_peak - 1


def max_drawdown(returns: pd.Series) -> float:
    """Peor drawdown del periodo, como número negativo (-0.34 = -34 %)."""
    return drawdown(returns).min()


def annual_returns(returns: pd.Series) -> pd.Series:
    """Rentabilidad compuesta de cada año natural."""
    return (1 + returns).groupby(returns.index.year).prod() - 1


def summary(returns: pd.Series, risk_free: float = 0.0) -> pd.Series:
    """Tabla resumen con las métricas principales."""
    return pd.Series(
        {
            "CAGR": cagr(returns),
            "Volatilidad anual": annual_volatility(returns),
            "Sharpe": sharpe_ratio(returns, risk_free),
            "Max drawdown": max_drawdown(returns),
        },
        name=returns.name,
    )
