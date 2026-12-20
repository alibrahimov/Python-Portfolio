# Ali Ibrahimov – Quantitative Finance & Data Projects
![Quant CI](https://github.com/alibrahimov/Python-Portfolio/actions/workflows/quant-ci.yml/badge.svg)

Financial data analyst with an MSc in Finance with Data Science from UCL. I use Python for risk, portfolio construction, fixed income and testing whether a forecasting signal holds up out of sample.

## Featured projects

| Project | What it does | Result |
| :--- | :--- | :--- |
| [Portfolio Optimizer](Portfolio_Optimizer) | Long-only mean-variance frontier for AAPL, MSFT, NVDA and AMZN (2018–2023), picks the max-Sharpe portfolio and estimates its 20-day 95% VaR by Monte Carlo. | Sharpe 1.12, 20-day 95% VaR 11.7% (in-sample) |
| [AR-GARCH Volatility Targeting](AR_GARCH_Volatility_Targeting) | AR(1) sets the direction on SPY, GARCH(1,1) sizes the position to a 10% annual volatility target, refitted monthly on a rolling 3-year window. | After costs: same Sharpe as SPY (0.88) with max drawdown −12.8% vs −33.7% |
| [Yield Curve Analysis](Yield_Curve_Analysis) | Bond price, YTM, duration, convexity and DV01; bootstraps spot rates from coupon bonds and fits a Nelson-Siegel curve. | Nelson-Siegel fit within 0.4 bp of the bootstrapped curve |
| [Stochastic Pricing Engine](Stochastic_Pricing_Engine) | Prices a European call by Monte Carlo under GBM and checks it against Black-Scholes. C++ version of the loop (pybind11). | MC 10.35 vs Black-Scholes 10.45 (50,000 paths) |
| [Cross-Sectional ML Factor Model](Cross_Sectional_ML_Arbitrage) | Random forest ranks 50 US large caps on momentum, volatility and short-term reversal, then trades the top and bottom decile monthly. | No out-of-sample edge (rank IC ≈ 0) |

Each project folder has its own README with the method, results, chart and limitations.

![Efficient frontier](Portfolio_Optimizer/results/portfolio_frontier.png)

## Tests and CI
Unit tests cover the portfolio optimizer (long-only weights, VaR against the normal quantile), the yield curve (par pricing, YTM solver, DV01, bootstrap repricing) and the pricing engine (Black-Scholes value, Monte Carlo convergence). GitHub Actions runs them on every push.

## Archive

[archive](archive) holds older learning projects (CAPM factor model, ARIMA forecast comparison, pairs trading, intraday backtest, stochastic calculus, PCA). They are kept for reference and are not maintained.

## Running the code

```bash
git clone https://github.com/alibrahimov/Python-Portfolio.git
cd Python-Portfolio
pip install -r requirements.txt
python -m pytest -q
cd Portfolio_Optimizer && python portfolio_optimizer.py
```

With Docker:

```bash
docker build -t quant-portfolio .
docker run -it quant-portfolio
```

Market data comes from Yahoo Finance through yfinance, so results can change slightly with the download date. Results were produced on 20 December 2026.

## Contact

- LinkedIn: https://www.linkedin.com/in/ali-ibrahimov/
- Email: ali.ibrahimov4@gmail.com