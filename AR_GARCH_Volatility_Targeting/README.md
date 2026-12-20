# AR-GARCH Volatility-Targeted Strategy

## Overview
A time-series strategy on SPY. An AR(1) model gives the direction (long or short) and a GARCH(1,1) model scales the position so the strategy runs at a 10% annual volatility target.

## Method
1. **Direction:** every 21 trading days, fit `ARIMA(1,0,0)` on the previous 756 days (about 3 years) of log returns. The sign of the forecast sets long or short for the next 21 days.
2. **Volatility forecast:** fit `GARCH(1,1)` on the same window and forecast daily volatility for the next 21 days, then annualise it (× √252).
3. **Position size:** `10% target / forecast annual volatility`, capped at 2x leverage.
4. **P&L:** position × next-day simple return. Models only see data up to the rebalance date.

## Results (January 2013 – December 2024, out of sample)

![Equity curve](results/ar_garch_equity_curve.png)

| Metric | Value |
| :--- | ---: |
| CAGR | 9.15% |
| Annualised volatility | 9.95% |
| Sharpe ratio (rf = 0) | 0.93 |
| Max drawdown | −12.7% |

Realised volatility landed at 9.95% against the 10% target, so the GARCH sizing does what it is meant to. The first three years (2010–2012) are used only for the initial fit.

## Limitations
- No transaction costs or financing costs for leverage.
- One asset and one parameter set (756-day window, 21-day rebalance); no sensitivity analysis yet.

## How to Run
```bash
pip install pandas numpy yfinance statsmodels arch matplotlib
python ar_garch_model.py
```
`live_signal_generator.py` fits the same models on the latest data and prints today's direction and position size.