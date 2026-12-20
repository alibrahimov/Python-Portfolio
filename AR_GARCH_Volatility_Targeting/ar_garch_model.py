import os
import logging
import warnings

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

TRADING_DAYS = 252


class ARGarchVolatilityTargeting:

    def __init__(self, ticker: str = "SPY", start_date: str = "2010-01-01", end_date: str = "2025-01-01",
                 train_window: int = 756, rebalance_freq: int = 21, target_vol: float = 0.10,
                 max_leverage: float = 2.0):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.train_window = train_window
        self.rebalance_freq = rebalance_freq
        self.target_vol = target_vol          # annual volatility target
        self.max_leverage = max_leverage      # cap on gross exposure

        self.prices = pd.Series(dtype=float)
        self.log_returns = pd.Series(dtype=float)
        self.simple_returns = pd.Series(dtype=float)
        self.strategy_returns = pd.Series(dtype=float)

    def fetch_data(self) -> None:
        logging.info(f"Fetching data for {self.ticker} from {self.start_date} to {self.end_date}")
        data = yf.download(self.ticker, start=self.start_date, end=self.end_date, auto_adjust=True, progress=False)
        self.prices = data["Close"].squeeze().dropna()
        self.log_returns = np.log(self.prices).diff().dropna()            # used to fit the models
        self.simple_returns = self.prices.pct_change().dropna()           # used for P&L

    def run_backtest(self) -> pd.DataFrame:
        logging.info(f"Starting rolling backtest (window {self.train_window}, step {self.rebalance_freq})...")

        realized = []
        dates = []

        for t in range(self.train_window, len(self.log_returns), self.rebalance_freq):
            train = self.log_returns.iloc[t - self.train_window: t]

            # Direction: sign of the AR(1) forecast, fitted only on past data
            ar_forecast = ARIMA(train.values, order=(1, 0, 0)).fit().forecast(steps=self.rebalance_freq)
            direction = np.sign(ar_forecast)

            # Size: GARCH(1,1) forecasts DAILY volatility, so annualise it before comparing with the annual target
            garch_fit = arch_model(train.values * 100, vol="Garch", p=1, q=1).fit(disp="off")
            daily_vol = np.sqrt(garch_fit.forecast(horizon=self.rebalance_freq).variance.values[-1]) / 100
            annual_vol = daily_vol * np.sqrt(TRADING_DAYS)
            leverage = np.minimum(self.target_vol / annual_vol, self.max_leverage)

            future = self.simple_returns.iloc[t: t + self.rebalance_freq]
            k = len(future)
            realized.extend(direction[:k] * leverage[:k] * future.values)
            dates.extend(future.index)

        self.strategy_returns = pd.Series(realized, index=dates)
        logging.info("Backtest complete.")
        return self._calculate_metrics()

    def _calculate_metrics(self) -> pd.DataFrame:
        r = self.strategy_returns
        cum = (1 + r).cumprod()
        cagr = cum.iloc[-1] ** (TRADING_DAYS / len(r)) - 1
        vol = r.std() * np.sqrt(TRADING_DAYS)
        sharpe = r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else 0.0
        max_dd = (cum / cum.cummax() - 1).min()
        self.cum_returns = cum

        return pd.DataFrame({
            "Metric": ["CAGR", "Annualized Volatility", "Sharpe Ratio (rf = 0)", "Max Drawdown"],
            "Value": [round(cagr, 4), round(vol, 4), round(sharpe, 4), round(max_dd, 4)],
        })

    def plot_equity_curve(self, path: str = "results/ar_garch_equity_curve.png") -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.plot(self.cum_returns, label="AR-GARCH volatility-targeted strategy")
        plt.title(f"Equity Curve: AR-GARCH Volatility Targeting ({self.ticker})")
        plt.ylabel("Growth of 1")
        plt.xlabel("Date")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.show()


if __name__ == "__main__":
    strategy = ARGarchVolatilityTargeting()
    strategy.fetch_data()
    performance = strategy.run_backtest()

    print("\n--- Strategy Performance ---")
    print(performance.to_string(index=False))
    os.makedirs("results", exist_ok=True)
    performance.to_csv("results/ar_garch_metrics.csv", index=False)
    strategy.plot_equity_curve()