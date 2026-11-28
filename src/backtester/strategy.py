"""Estrategia de cruce de medias móviles."""

import pandas as pd


def sma_crossover(
    prices: pd.Series,
    fast: int = 50,
    slow: int = 200,
    cost_bps: float = 0.0,
) -> pd.DataFrame:
    """Backtest de cruce de medias: invertido si SMA(fast) > SMA(slow), en liquidez si no.

    Parámetros
    ----------
    prices : precios de cierre (idealmente ajustados), indexados por fecha.
    fast, slow : ventanas de las medias móviles, en días.
    cost_bps : coste por operación en puntos básicos (1 bp = 0,01 %) sobre el
        nominal operado. Entrar o salir del todo cuesta `cost_bps`.

    Devuelve un DataFrame con una fila por día y las columnas:
    price, sma_fast, sma_slow, signal, position, asset_ret, strategy_ret.
    """
    if fast >= slow:
        raise ValueError("fast debe ser menor que slow")

    df = pd.DataFrame({"price": prices})
    df["sma_fast"] = df["price"].rolling(fast).mean()
    df["sma_slow"] = df["price"].rolling(slow).mean()

    # Señal calculada con el cierre del día t (NaN > NaN es False -> 0 en el arranque).
    df["signal"] = (df["sma_fast"] > df["sma_slow"]).astype(int)

    # Clave anti look-ahead: la posición de hoy es la señal de AYER.
    df["position"] = df["signal"].shift(1)

    df["asset_ret"] = df["price"].pct_change()

    # Cuánto cambia la posición cada día: 1 = entrar o salir, 0 = nada.
    trades = df["position"].diff().abs()
    df["strategy_ret"] = df["position"] * df["asset_ret"] - trades * cost_bps / 10_000

    # Empezamos el primer día en que la posición se basa en una SMA lenta completa.
    # Así estrategia y buy & hold se comparan exactamente sobre el mismo periodo.
    ready = df["sma_slow"].shift(1).notna()
    return df[ready]
