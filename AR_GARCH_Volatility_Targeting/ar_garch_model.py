import os
import re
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


def performance(r: pd.Series) -> dict:
    cum = (1 + r).cumprod()
    return {
        "CAGR": cum.iloc[-1] ** (TRADING_DAYS / len(r)) - 1,
        "Annualised volatility": r.std() * np.sqrt(TRADING_DAYS),
        "Sharpe ratio (rf = 0)": r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else 0.0,
        "Max drawdown": (cum / cum.cummax() - 1).min(),
    }


class ARGarchVolatilityTargeting:

    def __init__(self, ticker: str = "SPY", start_date: str = "2010-01-01", end_date: str = "2025-01-01",
                 train_window: int = 756, rebalance_freq: int = 21, target_vol: float = 0.10,
                 max_leverage: float = 2.0, cost_bps: float = 5.0):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.train_window = train_window
        self.rebalance_freq = rebalance_freq
        self.target_vol = target_vol          # annual volatility target
        self.max_leverage = max_leverage      # cap on gross exposure
        self.cost_bps = cost_bps              # cost per unit of traded notional, in basis points

    def fetch_data(self) -> None:
        logging.info(f"Fetching data for {self.ticker} from {self.start_date} to {self.end_date}")
        data = yf.download(self.ticker, start=self.start_date, end=self.end_date, auto_adjust=True, progress=False)
        self.prices = data["Close"].squeeze().dropna()
        self.log_returns = np.log(self.prices).diff().dropna()            # used to fit the models
        self.simple_returns = self.prices.pct_change().dropna()           # used for P&L

    def run_backtest(self) -> pd.DataFrame:
        logging.info(f"Starting rolling backtest (window {self.train_window}, step {self.rebalance_freq})...")

        positions, dates = [], []
        for t in range(self.train_window, len(self.log_returns), self.rebalance_freq):
            train = self.log_returns.iloc[t - self.train_window: t]

            # Direction: sign of the AR(1) forecast, fitted only on past data
            ar_forecast = ARIMA(train.values, order=(1, 0, 0)).fit().forecast(steps=self.rebalance_freq)
            direction = np.sign(ar_forecast)

            # Size: GARCH(1,1) forecasts DAILY volatility, so annualise it before comparing with the annual target
            garch_fit = arch_model(train.values * 100, vol="Garch", p=1, q=1).fit(disp="off")
            daily_vol = np.sqrt(garch_fit.forecast(horizon=self.rebalance_freq).variance.values[-1]) / 100
            leverage = np.minimum(self.target_vol / (daily_vol * np.sqrt(TRADING_DAYS)), self.max_leverage)

            future = self.simple_returns.iloc[t: t + self.rebalance_freq]
            k = len(future)
            positions.extend(direction[:k] * leverage[:k])
            dates.extend(future.index)

        self.positions = pd.Series(positions, index=dates)
        asset = self.simple_returns.loc[self.positions.index]
        turnover = self.positions.diff().abs().fillna(self.positions.abs())

        self.gross_returns = self.positions * asset
        self.net_returns = self.gross_returns - turnover * self.cost_bps / 10000
        self.benchmark_returns = asset

        logging.info("Backtest complete.")
        table = pd.DataFrame({
            "Strategy (gross)": performance(self.gross_returns),
            f"Strategy (net of {self.cost_bps:g} bp costs)": performance(self.net_returns),
            f"{self.ticker} buy-and-hold": performance(self.benchmark_returns),
        })
        table.loc["Average annual turnover"] = [turnover.mean() * TRADING_DAYS] * 2 + [0.0]
        self.table = table
        return table

    def plot_equity_curve(self, path: str = "results/ar_garch_equity_curve.png") -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.plot((1 + self.net_returns).cumprod(), label=f"AR-GARCH strategy (net of {self.cost_bps:g} bp costs)")
        plt.plot((1 + self.benchmark_returns).cumprod(), label=f"{self.ticker} buy-and-hold", alpha=0.7)
        plt.title(f"AR-GARCH Volatility Targeting vs Buy-and-Hold ({self.ticker})")
        plt.ylabel("Growth of 1")
        plt.xlabel("Date")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.show()

    def write_results_to_readme(self, path: str = "README.md") -> None:
        """Replace the block between the RESULTS markers in the README with the latest table."""
        start, end = self.positions.index[0], self.positions.index[-1]
        lines = [f"Out-of-sample period: {start:%B %Y} – {end:%B %Y}.", "",
                 "| Metric | " + " | ".join(self.table.columns) + " |",
                 "| :--- |" + " ---: |" * len(self.table.columns)]
        for metric, row in self.table.iterrows():
            if metric in ("Sharpe ratio (rf = 0)", "Average annual turnover"):
                cells = [f"{v:.2f}" for v in row]
            else:
                cells = [f"{v * 100:.1f}%" for v in row]
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        block = "<!-- RESULTS START -->\n" + "\n".join(lines) + "\n<!-- RESULTS END -->"

        with open(path) as f:
            text = f.read()
        text = re.sub(r"<!-- RESULTS START -->.*?<!-- RESULTS END -->", lambda _: block, text, flags=re.S)
        with open(path, "w") as f:
            f.write(text)
        logging.info(f"Results table written to {path}")


if __name__ == "__main__":
    strategy = ARGarchVolatilityTargeting()
    strategy.fetch_data()
    table = strategy.run_backtest()

    print("\n--- Strategy Performance ---")
    print(table.round(4).to_string())
    os.makedirs("results", exist_ok=True)
    table.to_csv("results/ar_garch_metrics.csv")
    strategy.plot_equity_curve()
    strategy.write_results_to_readme()