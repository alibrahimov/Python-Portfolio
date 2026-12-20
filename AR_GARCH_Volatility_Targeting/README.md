# AR-GARCH Volatility-Targeted Strategy

## Overview
A time-series strategy on SPY. An AR(1) model gives the direction (long or short) and a GARCH(1,1) model scales the position so the strategy runs at a 10% annual volatility target. The results are compared with simply buying and holding SPY.

## Method
1. **Direction:** every 21 trading days, fit `ARIMA(1,0,0)` on the previous 756 days (about 3 years) of log returns. The sign of the forecast sets long or short for the next 21 days.
2. **Volatility forecast:** fit `GARCH(1,1)` on the same window and forecast daily volatility for the next 21 days, then annualise it (× √252).
3. **Position size:** `10% target / forecast annual volatility`, capped at 2x leverage.
4. **P&L:** position × next-day simple return. Models only see data up to the rebalance date.
5. **Costs:** 5 bp per unit of traded notional (assumption), charged on every change in position.

## Results

![Equity curve](results/ar_garch_equity_curve.png)

<!-- RESULTS START -->
Out-of-sample period: January 2013 – December 2024.

| Metric | Strategy (gross) | Strategy (net of 5 bp costs) | SPY buy-and-hold |
| :--- | ---: | ---: | ---: |
| CAGR | 9.2% | 8.6% | 14.3% |
| Annualised volatility | 10.0% | 10.0% | 16.7% |
| Sharpe ratio (rf = 0) | 0.93 | 0.88 | 0.88 |
| Max drawdown | -12.7% | -12.8% | -33.7% |
| Average annual turnover | 9.25 | 9.25 | 0.00 |
<!-- RESULTS END -->

After costs, the strategy matches SPY's Sharpe ratio (0.88 vs 0.88) with about 60% of its volatility and about a third of its worst drawdown (−12.8% vs −33.7%), but earns less (8.7% vs 14.3% a year). Figures as of the 20 December 2026 run.

The table above is written by `ar_garch_model.py` each time it runs, so it always matches the code. The first three years of data (2010–2012) are used only for the initial fit.

## Limitations
- One asset and one parameter set (756-day window, 21-day rebalance); no sensitivity analysis yet.
- Leverage financing costs are not included.

## How to Run
```bash
pip install pandas numpy yfinance statsmodels arch matplotlib
python ar_garch_model.py
```
`live_signal_generator.py` fits the same models on the latest data and prints today's direction and position size.