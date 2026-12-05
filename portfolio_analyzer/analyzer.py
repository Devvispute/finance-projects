"""
Portfolio Analyzer
==================
Downloads historical prices and computes the core portfolio metrics:
total/annual return, volatility, Sharpe ratio, max drawdown, and correlations.

Usage:
    python analyzer.py                         # default portfolio
    python analyzer.py --tickers AAPL MSFT SPY --weights 0.4 0.4 0.2
    python analyzer.py --demo                  # offline: simulated prices
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRADING_DAYS = 252
OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def load_prices(tickers, start, demo=False):
    """Daily closing prices, one column per ticker."""
    if not demo:
        try:
            import yfinance as yf
            data = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
            if isinstance(data, pd.Series):
                data = data.to_frame(tickers[0])
            data = data.dropna()
            if not data.empty:
                return data[tickers]
            print("No data returned, falling back to demo prices.")
        except Exception as e:  # no internet, yfinance missing, etc.
            print(f"Could not download prices ({e}); using demo prices.")
    return simulate_prices(tickers)


def simulate_prices(tickers, days=TRADING_DAYS * 5, seed=42):
    """Geometric Brownian motion prices so the project runs offline."""
    rng = np.random.default_rng(seed)
    n = len(tickers)
    mu = rng.uniform(0.04, 0.15, n) / TRADING_DAYS
    sigma = rng.uniform(0.15, 0.35, n) / np.sqrt(TRADING_DAYS)
    corr = 0.5 * np.ones((n, n)) + 0.5 * np.eye(n)
    shocks = rng.multivariate_normal(np.zeros(n), corr, size=days)
    rets = mu - 0.5 * sigma**2 + sigma * shocks
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.DataFrame(prices, index=idx, columns=tickers)


def max_drawdown(value_series):
    running_peak = value_series.cummax()
    drawdown = value_series / running_peak - 1
    return drawdown.min(), drawdown


def analyze(prices, weights, risk_free=0.02):
    returns = prices.pct_change().dropna()
    port_returns = returns @ weights
    port_value = (1 + port_returns).cumprod()

    years = len(port_returns) / TRADING_DAYS
    total_return = port_value.iloc[-1] - 1
    annual_return = port_value.iloc[-1] ** (1 / years) - 1
    annual_vol = port_returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = (annual_return - risk_free) / annual_vol
    mdd, drawdown = max_drawdown(port_value)

    per_asset = pd.DataFrame({
        "Annual return": (1 + returns.mean()) ** TRADING_DAYS - 1,
        "Annual volatility": returns.std() * np.sqrt(TRADING_DAYS),
        "Weight": weights,
    })
    summary = {
        "Total return": total_return,
        "Annual return (CAGR)": annual_return,
        "Annual volatility": annual_vol,
        "Sharpe ratio": sharpe,
        "Max drawdown": mdd,
    }
    return summary, per_asset, returns.corr(), port_value, drawdown


def plot(port_value, drawdown, corr, prices):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    (prices / prices.iloc[0]).plot(ax=axes[0, 0], lw=1.2)
    axes[0, 0].set_title("Assets, growth of $1")

    port_value.plot(ax=axes[0, 1], color="#2a6f97", lw=1.6)
    axes[0, 1].set_title("Portfolio, growth of $1")

    drawdown.plot(ax=axes[1, 0], color="#c0392b")
    axes[1, 0].fill_between(drawdown.index, drawdown, 0, color="#c0392b", alpha=0.2)
    axes[1, 0].set_title("Portfolio drawdown")

    im = axes[1, 1].imshow(corr, cmap="Blues", vmin=-1, vmax=1)
    axes[1, 1].set_xticks(range(len(corr)), corr.columns, rotation=45)
    axes[1, 1].set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            axes[1, 1].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    axes[1, 1].set_title("Return correlations")
    fig.colorbar(im, ax=axes[1, 1], shrink=0.8)

    for ax in axes.flat[:3]:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "portfolio_report.png")
    fig.savefig(path, dpi=120)
    return path


def main():
    p = argparse.ArgumentParser(description="Portfolio analyzer")
    p.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "JNJ", "SPY", "GLD"])
    p.add_argument("--weights", nargs="+", type=float)
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--risk-free", type=float, default=0.02)
    p.add_argument("--demo", action="store_true", help="use simulated prices (offline)")
    a = p.parse_args()

    weights = np.array(a.weights or [1 / len(a.tickers)] * len(a.tickers))
    if len(weights) != len(a.tickers):
        p.error("--weights must have one value per ticker")
    weights = weights / weights.sum()

    prices = load_prices(a.tickers, a.start, a.demo)
    summary, per_asset, corr, value, dd = analyze(prices, weights, a.risk_free)

    print(f"\nPeriod: {prices.index[0].date()} to {prices.index[-1].date()}\n")
    print("Portfolio")
    for k, v in summary.items():
        print(f"  {k:<22} {v:>8.2f}" if k == "Sharpe ratio" else f"  {k:<22} {v:>8.2%}")
    print("\nPer asset")
    print(per_asset.to_string(formatters={c: "{:.2%}".format for c in per_asset.columns}))
    print(f"\nChart saved to {plot(value, dd, corr, prices)}")


if __name__ == "__main__":
    main()
