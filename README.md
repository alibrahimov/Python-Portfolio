# Ali Ibrahimov – Quantitative Finance & Data Projects
![Quant CI](https://github.com/alibrahimov/Python-Portfolio/actions/workflows/quant-ci.yml/badge.svg)

Financial data analyst with an MSc in Finance with Data Science from UCL. I use Python for risk, portfolio construction, fixed income and testing whether a forecasting signal holds up out of sample.

## Featured projects

| Project | What it does | Result |
| :--- | :--- | :--- |
| [Portfolio Optimizer](quant-portfolio-optimizer.py) | Long-only mean-variance frontier for AAPL, MSFT, NVDA and AMZN (2018–2023), picks the max-Sharpe portfolio and estimates its 20-day 95% VaR by Monte Carlo. | Sharpe 1.12, 20-day 95% VaR 11.7% |
| [AR-GARCH Volatility Targeting](AR_GARCH_Volatility_Targeting) | AR(1) sets the direction on SPY, GARCH(1,1) sizes the position to a 10% annual volatility target, refitted monthly on a rolling 3-year window. | Realised vol 9.95%, Sharpe 0.93, max drawdown −12.7% (2013–2024) |
| [Yield Curve Analysis](Fixed_Income_Yield_Curve_Analysis.py) | Bond price, YTM, duration, convexity and DV01; bootstraps spot rates from coupon bonds and fits a Nelson-Siegel curve. | Nelson-Siegel fit within 0.4 bp of the bootstrapped curve |
| [Stochastic Pricing Engine](Stochastic_Pricing_Engine) | Prices a European call by Monte Carlo under GBM and checks it against Black-Scholes. C++ version of the loop (pybind11) and unit tests in CI. | MC 10.35 vs Black-Scholes 10.45 (50,000 paths) |
| [Cross-Sectional ML Factor Model](Cross_Sectional_ML_Arbitrage) | Random forest ranks 50 US large caps on momentum, volatility and short-term reversal, then trades the top and bottom decile monthly. | No out-of-sample edge (rank IC ≈ 0) – see README |

### Portfolio Optimizer

![Efficient frontier](results/portfolio_frontier.png)

| Metric | Value |
| :--- | ---: |
| Weights | AAPL 34.8%, MSFT 37.4%, NVDA 27.7%, AMZN 0% |
| Expected annual return | 36.5% |
| Annual volatility | 32.6% |
| Sharpe ratio (rf = 0) | 1.12 |
| 20-day 95% VaR | 11.7% |

Mean returns and the covariance matrix are estimated on the same 2018–2023 data, so the frontier is in-sample. The VaR assumes normally distributed daily returns.

### Yield Curve Analysis

![Yield curve](results/yield_curve.png)

5-year bond, 5% coupon, 6% yield: price 95.73, modified duration 4.34, convexity 22.3, DV01 0.042. The bond prices used for bootstrapping are illustrative, not market data.

| Maturity | Spot rate | 1y forward | Nelson-Siegel fit |
| :---: | ---: | ---: | ---: |
| 1 | 4.04% | 4.57% | 4.04% |
| 2 | 4.30% | 5.42% | 4.31% |
| 3 | 4.68% | 6.42% | 4.67% |
| 4 | 5.11% | 7.61% | 5.11% |
| 5 | 5.60% | – | 5.60% |

## Archive

[archive](archive) holds older learning projects (CAPM factor model, ARIMA forecast comparison, pairs trading, intraday backtest, stochastic calculus, PCA). They are kept for reference and are not maintained.

## Running the code

```bash
git clone https://github.com/alibrahimov/Python-Portfolio.git
cd Python-Portfolio
pip install -r requirements.txt
python quant-portfolio-optimizer.py
cd Stochastic_Pricing_Engine && python -m pytest -q
```

With Docker:

```bash
docker build -t quant-portfolio .
docker run -it quant-portfolio
```

Market data comes from Yahoo Finance through yfinance, so results can change slightly with the download date. Results above were produced on 20 December 2026.

## Contact

- LinkedIn: https://www.linkedin.com/in/ali-ibrahimov/
- Email: ali.ibrahimov4@gmail.com