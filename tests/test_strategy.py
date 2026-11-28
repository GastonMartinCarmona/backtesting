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
    """Cambiar los precios del futuro no debe alterar las decisiones del pasado."""
    base = sma_crossover(random_prices, fast=5, slow=20)

    k = 150  # a partir de este día "falsificamos" el futuro
    altered = random_prices.copy()
    altered.iloc[k:] *= 3.0
    alt = sma_crossover(altered, fast=5, slow=20)

    day_k = random_prices.index[k]
    # La posición del día k se decidió con datos hasta k-1: debe ser idéntica.
    pd.testing.assert_series_equal(base["position"].loc[:day_k], alt["position"].loc[:day_k])
    # Y los retornos de la estrategia antes de k, también.
    before_k = base.index < day_k
    pd.testing.assert_series_equal(
        base["strategy_ret"][before_k], alt["strategy_ret"][before_k]
    )


def test_strategy_follows_asset_when_invested():
    # Precios siempre crecientes -> la media rápida siempre está por encima.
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
    # 19 días sin SMA(20) + 1 día de desfase de la posición = 20 días descartados
    assert df.index[0] == random_prices.index[20]
    assert not df.isna().any().any()


def test_fast_must_be_smaller_than_slow(random_prices):
    with pytest.raises(ValueError):
        sma_crossover(random_prices, fast=200, slow=50)
