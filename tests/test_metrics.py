import numpy as np
import pandas as pd
import pytest

from backtester import metrics


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


# ---------- CAGR ----------

def test_cagr_doubling_in_two_years_is_sqrt2_minus_1():
    # 504 days (2 years) with the daily return that doubles the capital.
    daily = 2 ** (1 / 504) - 1
    r = series([daily] * 504)
    assert metrics.cagr(r) == pytest.approx(np.sqrt(2) - 1)


def test_cagr_is_not_the_arithmetic_mean():
    # +50% then -50% in one year: the mean is 0% but 25% is lost.
    r = series([0.5, -0.5])
    assert metrics.cagr(r, periods_per_year=2) == pytest.approx(-0.25)


# ---------- Sharpe ----------

def test_sharpe_hand_calculated():
    # mean = 0.01, std (n-1) = 0.02/sqrt(3)  ->  daily Sharpe = sqrt(3)/2
    r = series([0.02, 0.0, 0.02, 0.0])
    assert metrics.sharpe_ratio(r) == pytest.approx(np.sqrt(3) / 2 * np.sqrt(252))


def test_sharpe_decreases_with_risk_free():
    rng = np.random.default_rng(0)
    r = series(rng.normal(0.0005, 0.01, 500))
    assert metrics.sharpe_ratio(r, risk_free=0.04) < metrics.sharpe_ratio(r, risk_free=0.0)


def test_sharpe_is_nan_without_volatility():
    assert np.isnan(metrics.sharpe_ratio(series([0.001] * 10)))


# ---------- Drawdown ----------

def test_max_drawdown_hand_calculated():
    # capital: 1.10 -> 0.55 -> 0.66; worst decline = 0.55/1.10 - 1 = -50%
    r = series([0.10, -0.50, 0.20])
    assert metrics.max_drawdown(r) == pytest.approx(-0.50)


def test_drawdown_counts_loss_from_initial_capital():
    # Losing from day one: capital 0.80 -> 0.88. Drawdown = -20%.
    r = series([-0.20, 0.10])
    assert metrics.max_drawdown(r) == pytest.approx(-0.20)


def test_no_drawdown_when_always_rising():
    assert metrics.max_drawdown(series([0.01, 0.02, 0.01])) == 0.0


# ---------- Annual returns ----------

def test_annual_returns_compound_within_each_year():
    idx = pd.to_datetime(["2020-06-01", "2020-12-31", "2021-03-01"])
    r = pd.Series([0.10, 0.10, -0.05], index=idx)
    result = metrics.annual_returns(r)
    assert result.loc[2020] == pytest.approx(1.1 * 1.1 - 1)  # 21%, not 20%
    assert result.loc[2021] == pytest.approx(-0.05)


def test_sharpe_accepts_a_series_of_rates():
    rng = np.random.default_rng(1)
    r = series(rng.normal(0.0005, 0.01, 300))
    constant = pd.Series(0.03, index=r.index)
    assert metrics.sharpe_ratio(r, risk_free=constant) == pytest.approx(
        metrics.sharpe_ratio(r, risk_free=0.03)
    )
