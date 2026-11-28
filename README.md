# Backtesting en Python

Framework ligero y testeado para hacer backtests de estrategias de trading sobre datos
históricos, con métricas de rentabilidad y riesgo.

Primer caso de estudio: **¿mejora un cruce de medias móviles 50/200 la relación
rentabilidad/riesgo de mantener el S&P 500?**

![Curva de capital: SMA 50/200 vs buy & hold](reports/figures/equity_curve.png)

## Resultados: SMA 50/200 sobre SPY (ene-2010 – nov-2026)

| | CAGR | Volatilidad | Sharpe | Max drawdown | Max drawdown 2022 |
|---|---|---|---|---|---|
| SMA 50/200 (10 pb/operación) | 8,6 % | 14,5 % | 0,64 | −33,7 % | −12,9 % |
| Buy & hold | **13,7 %** | 17,1 % | **0,84** | −33,7 % | −24,5 % |

**Conclusiones**

- La estrategia **no mejora a buy & hold** en este periodo: menor rentabilidad y menor Sharpe,
  pese a reducir la volatilidad.
- **No protege en caídas rápidas**: en el crash del COVID (2020) la media de 200 días reaccionó
  tarde. La estrategia sufrió la misma caída, vendió después del suelo y se perdió el rebote.
- **Sí protege en mercados bajistas prolongados**: en 2022 su drawdown fue aproximadamente la mitad.
- Los costes de transacción apenas influyen (16 operaciones en casi 17 años). El coste real
  es el *whipsaw*: salir y volver a entrar a peor precio.

Análisis completo con gráficos en
[`notebooks/01_sma_crossover_spy.ipynb`](notebooks/01_sma_crossover_spy.ipynb).

![Drawdowns](reports/figures/drawdown.png)

## Metodología

- **Datos:** SPY con precios ajustados por dividendos y splits (Yahoo Finance, vía `yfinance`),
  con caché local para que los resultados sean reproducibles.
- **Sin look-ahead bias:** la señal se calcula con el cierre del día *t* y la posición se aplica
  desde *t+1*. Un test (`test_no_look_ahead`) verifica que alterar los precios futuros no
  cambia las decisiones pasadas.
- **Mismo periodo para ambas estrategias:** 2009 se usa solo para calentar las medias de 200
  días; la evaluación empieza el 1 de enero de 2010.
- **Costes:** 10 pb por operación.
- **Métricas:** CAGR, volatilidad anualizada, Sharpe (√252), drawdown máximo sobre la curva
  de capital y rentabilidad por año natural. Cada métrica está testeada con valores
  calculados a mano.

### Limitaciones

- Un solo activo y un periodo mayoritariamente alcista.
- Parámetros 50/200 fijos (sin optimización ni validación *walk-forward*).
- La liquidez no se remunera (supuesto conservador para la estrategia).
- Ejecución al cierre; sin deslizamiento ni impuestos.

## Estructura

```
├── src/backtester/
│   ├── data.py        # Descarga y caché de precios
│   ├── strategy.py    # Cruce de medias móviles
│   └── metrics.py     # CAGR, Sharpe, drawdown, rentabilidad anual
├── notebooks/         # Análisis y visualización
├── tests/             # Tests unitarios (pytest)
├── reports/figures/   # Gráficos generados por los notebooks
├── data/              # Datos descargados (no se versionan)
├── environment.yml    # Entorno conda reproducible
└── pyproject.toml     # Configuración del paquete y de pytest
```

## Uso

```bash
git clone https://github.com/GastonMartinCarmona/backtesting.git
cd backtesting
conda env create -f environment.yml
conda activate backtesting

pytest            # ejecutar los tests
jupyter lab       # abrir los notebooks
```

```python
from backtester import metrics
from backtester.data import load_prices
from backtester.strategy import sma_crossover

prices = load_prices("SPY", start="2009-01-01")
bt = sma_crossover(prices, fast=50, slow=200, cost_bps=10).loc["2010":]
print(metrics.summary(bt["strategy_ret"]))
```

## Próximos pasos

- [ ] Remunerar la liquidez con el tipo de las letras del Tesoro (`^IRX`)
- [ ] Probar otros activos y periodos (p. ej. 2000–2009)
- [ ] Validación *walk-forward* de los parámetros
- [ ] Más estrategias: momentum, volatility targeting

## Licencia

[MIT](LICENSE)
