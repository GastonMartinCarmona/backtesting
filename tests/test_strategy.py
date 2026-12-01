import numpy as np
import pandas as pd
import pytest

from backtester.strategy import sma_crossover


def make_prices(values):
    dates = pd.bdate_range("2020-01-01", periods=len(values))
    return pd.Series(values, index=dates, dtype=float)


@pytest.fixture
def random_prices():
    rng = np.random.default_rng(seed=42)
    returns = rng.normal(0.0003, 0.01, size=300)
    return make_prices(100 * np.cumprod(1 + returns))


def test_position_is_previous_day_signal(random_prices):
    df = sma_crossover(random_prices, fast=5, slow=20)
    full_signal = (
        random_prices.rolling(5).mean() > random_prices.rolling(20).mean()
    ).astype(int)
    expected = full_signal.shift(1).loc[df.index]
    pd.testing.assert_series_equal(df["position"], expected, check_names=False)


def test_no_look_ahead(random_prices):
    """Changing future prices must not alter past decisions."""
    base = sma_crossover(random_prices, fast=5, slow=20)

    k = 150  # from this day on we "tamper with" the future
    altered = random_prices.copy()
    altered.iloc[k:] *= 3.0
    alt = sma_crossover(altered, fast=5, slow=20)

    day_k = random_prices.index[k]
    # The position on day k was decided with data up to k-1: it must be identical.
    pd.testing.assert_series_equal(base["position"].loc[:day_k], alt["position"].loc[:day_k])
    # And so must the strategy returns before k.
    before_k = base.index < day_k
    pd.testing.assert_series_equal(
        base["strategy_ret"][before_k], alt["strategy_ret"][before_k]
    )


def test_strategy_follows_asset_when_invested():
    # Always-rising prices -> the fast average is always above.
    prices = make_prices(np.linspace(100, 200, 60))
    df = sma_crossover(prices, fast=3, slow=10)
    invested = df[df["position"] == 1]
    assert len(invested) > 0
    pd.testing.assert_series_equal(
        invested["strategy_ret"], invested["asset_ret"], check_names=False
    )


def test_transaction_costs_reduce_returns(random_prices):
    free = sma_crossover(random_prices, fast=5, slow=20, cost_bps=0)
    costly = sma_crossover(random_prices, fast=5, slow=20, cost_bps=10)
    assert costly["strategy_ret"].sum() < free["strategy_ret"].sum()


def test_starts_when_slow_sma_is_available(random_prices):
    df = sma_crossover(random_prices, fast=5, slow=20)
    # 19 days without SMA(20) + 1 day of position lag = 20 days dropped
    assert df.index[0] == random_prices.index[20]
    assert not df.isna().any().any()


def test_fast_must_be_smaller_than_slow(random_prices):
    with pytest.raises(ValueError):
        sma_crossover(random_prices, fast=200, slow=50)


# ---------- Interest on cash ----------

def test_cash_earns_nothing_by_default(random_prices):
    df = sma_crossover(random_prices, fast=5, slow=20)
    assert (df["cash_ret"] == 0).all()


def test_strategy_earns_cash_rate_when_out_of_the_market():
    # Always-falling prices -> the fast average is always below: always in cash.
    prices = make_prices(np.linspace(200, 100, 60))
    rate = pd.Series(0.05, index=prices.index)
    df = sma_crossover(prices, fast=3, slow=10, cash_rate=rate)
    assert (df["position"] == 0).all()
    expected_daily = 1.05 ** (1 / 252) - 1
    assert df["strategy_ret"].to_numpy() == pytest.approx(expected_daily)


def test_cash_rate_has_no_look_ahead_and_fills_missing_days(random_prices):
    # The rate jumps from 1% to 5% on day k: the new rate is only earned from k+1.
    k = 100
    rate = pd.Series(0.01, index=random_prices.index)
    rate.iloc[k:] = 0.05
    rate = rate.drop(random_prices.index[k + 5])  # a day without a quote
    df = sma_crossover(random_prices, fast=5, slow=20, cash_rate=rate)

    dates = random_prices.index
    assert df.loc[dates[k], "cash_rate"] == 0.01
    assert df.loc[dates[k + 1], "cash_rate"] == 0.05
    assert df.loc[dates[k + 6], "cash_rate"] == 0.05  # filled with the last known rate
    assert not df["cash_rate"].isna().any()
