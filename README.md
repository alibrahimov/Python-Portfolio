# Ali Ibrahimov – Quantitative Finance & Data Projects

Financial data analyst with an MSc in Finance with Data Science from UCL. I use Python and SQL for credit and market risk, portfolio construction, fixed income and testing whether a forecasting signal holds up out of sample.

## Featured projects

| Project | What it does | Result |
| :--- | :--- | :--- |
| [SME Credit Risk](https://github.com/alibrahimov/credit-risk-ecl) | Scorecard, default probability, loss severity and IFRS 9 expected loss on 1.24 million US small business loans, with the data model in SQL (dbt) and a stress test checked against 2008 and 2020. | Gini 0.42 on later loans. At the end of 2007 the model would have predicted only half of the charge-offs that followed. |
| [Portfolio Optimizer](https://github.com/alibrahimov/portfolio-optimizer) | Mean-variance frontier, a walk-forward test against equal weights, and a VaR backtest of five methods with the Kupiec and Christoffersen tests. | Sharpe ratio 1.12 in sample, 0.96 out of sample. Normal VaR has twice as many 99% exceptions as expected. |
| [AR-GARCH Volatility Targeting](https://github.com/alibrahimov/ar-garch-volatility-targeting) | AR(1) sets the direction on SPY and GARCH(1,1) sizes the position to a 10% annual volatility target, with a sensitivity analysis and a hold-out period. | About the same Sharpe ratio as SPY (0.78 vs 0.80) with a max drawdown of −12.8% vs −33.7%. The AR(1) signal adds nothing. |
| [Yield Curve Analysis](https://github.com/alibrahimov/yield-curve-analysis) | Bootstraps the US Treasury spot curve, checks it against the Federal Reserve's curve, fits Nelson-Siegel and Svensson, and measures the rate risk of a bond portfolio. | 6.2 bp average gap to the Fed curve. Duration and convexity explain the 2026 loss within 0.5%. |
| [Stochastic Pricing Engine](https://github.com/alibrahimov/stochastic-pricing-engine) | Prices European and Asian calls by Monte Carlo in NumPy and C++ (pybind11), checked against closed-form prices. | A control variate makes the standard error 36 times smaller. |
| [Cross-Sectional ML Factor Model](https://github.com/alibrahimov/cross-sectional-ml-factor) | Random forest ranks US stocks and trades the top and bottom tenth, on today's large caps and on the real historical members of the S&P 500. | Sharpe ratio 0.61 on today's list, −0.12 on the real index members: survivorship bias. |

Each project has its own repository with the code, method, results and limitations. This repository is the index.

## Archive

[archive](archive) holds older learning projects (CAPM factor model, ARIMA forecast comparison, pairs trading, intraday backtest, stochastic calculus, PCA). They are kept for reference and are not maintained.

Loan data comes from the US Small Business Administration, rates from the US Treasury and the Federal Reserve, and stock prices mostly from Yahoo Finance, so stock results can change slightly with the download date. Results were produced on 24 December 2026.

## Contact

- LinkedIn: https://www.linkedin.com/in/ali-ibrahimov/
- Email: ali.ibrahimov4@gmail.com
