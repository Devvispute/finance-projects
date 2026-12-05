"""
Options Pricing Calculator (Black-Scholes)
==========================================
Prices European calls and puts, computes the Greeks, backs out implied
volatility from a market price, and charts how the price reacts.

Usage:
    python black_scholes.py --S 100 --K 105 --T 0.5 --r 0.03 --sigma 0.25
    python black_scholes.py --S 100 --K 105 --T 0.5 --r 0.03 --market-price 6.10 --type call
"""
import argparse
import os
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


@dataclass
class Option:
    S: float      # spot price
    K: float      # strike
    T: float      # years to expiry
    r: float      # risk-free rate (annual, continuous)
    sigma: float  # volatility (annual)
    kind: str = "call"

    def _d1_d2(self):
        d1 = (np.log(self.S / self.K) + (self.r + 0.5 * self.sigma**2) * self.T) / (
            self.sigma * np.sqrt(self.T))
        return d1, d1 - self.sigma * np.sqrt(self.T)

    def price(self):
        d1, d2 = self._d1_d2()
        disc_K = self.K * np.exp(-self.r * self.T)
        if self.kind == "call":
            return self.S * norm.cdf(d1) - disc_K * norm.cdf(d2)
        return disc_K * norm.cdf(-d2) - self.S * norm.cdf(-d1)

    def greeks(self):
        d1, d2 = self._d1_d2()
        sqrtT = np.sqrt(self.T)
        disc = np.exp(-self.r * self.T)
        gamma = norm.pdf(d1) / (self.S * self.sigma * sqrtT)
        vega = self.S * norm.pdf(d1) * sqrtT / 100            # per 1 vol point
        common_theta = -self.S * norm.pdf(d1) * self.sigma / (2 * sqrtT)
        if self.kind == "call":
            delta = norm.cdf(d1)
            theta = common_theta - self.r * self.K * disc * norm.cdf(d2)
            rho = self.K * self.T * disc * norm.cdf(d2) / 100
        else:
            delta = norm.cdf(d1) - 1
            theta = common_theta + self.r * self.K * disc * norm.cdf(-d2)
            rho = -self.K * self.T * disc * norm.cdf(-d2) / 100
        return {"Delta": delta, "Gamma": gamma, "Vega": vega,
                "Theta (per day)": theta / 365, "Rho": rho}


def implied_vol(market_price, S, K, T, r, kind="call"):
    """Volatility that makes the Black-Scholes price equal the market price."""
    f = lambda s: Option(S, K, T, r, s, kind).price() - market_price
    return brentq(f, 1e-4, 5.0)


def check_put_call_parity(S, K, T, r, sigma):
    c = Option(S, K, T, r, sigma, "call").price()
    p = Option(S, K, T, r, sigma, "put").price()
    return abs((c - p) - (S - K * np.exp(-r * T))) < 1e-8


def plot(opt):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    spots = np.linspace(opt.K * 0.6, opt.K * 1.4, 200)

    for vol in (0.15, opt.sigma, 0.45):
        prices = [Option(s, opt.K, opt.T, opt.r, vol, opt.kind).price() for s in spots]
        axes[0].plot(spots, prices, label=f"σ = {vol:.0%}")
    payoff = np.maximum(spots - opt.K, 0) if opt.kind == "call" else np.maximum(opt.K - spots, 0)
    axes[0].plot(spots, payoff, "k--", lw=1, label="Payoff at expiry")
    axes[0].set(title=f"{opt.kind.title()} price vs. spot", xlabel="Spot price", ylabel="Option price")
    axes[0].legend()

    times = np.linspace(opt.T, 0.002, 200)
    axes[1].plot(times * 365, [Option(opt.S, opt.K, t, opt.r, opt.sigma, opt.kind).price() for t in times])
    axes[1].invert_xaxis()
    axes[1].set(title="Time decay", xlabel="Days to expiry", ylabel="Option price")

    deltas = [Option(s, opt.K, opt.T, opt.r, opt.sigma, opt.kind).greeks()["Delta"] for s in spots]
    axes[2].plot(spots, deltas, color="#8e44ad")
    axes[2].axvline(opt.K, color="grey", ls=":", lw=1)
    axes[2].set(title="Delta vs. spot", xlabel="Spot price", ylabel="Delta")

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "option_charts.png")
    fig.savefig(path, dpi=120)
    return path


def main():
    p = argparse.ArgumentParser(description="Black-Scholes option calculator")
    p.add_argument("--S", type=float, default=100, help="spot price")
    p.add_argument("--K", type=float, default=105, help="strike price")
    p.add_argument("--T", type=float, default=0.5, help="years to expiry")
    p.add_argument("--r", type=float, default=0.03, help="risk-free rate")
    p.add_argument("--sigma", type=float, default=0.25, help="volatility")
    p.add_argument("--type", choices=["call", "put"], default="call")
    p.add_argument("--market-price", type=float, help="solve for implied volatility")
    a = p.parse_args()

    sigma = a.sigma
    if a.market_price is not None:
        sigma = implied_vol(a.market_price, a.S, a.K, a.T, a.r, a.type)
        print(f"Implied volatility from market price {a.market_price:.2f}: {sigma:.2%}")

    opt = Option(a.S, a.K, a.T, a.r, sigma, a.type)
    print(f"\n{a.type.upper()}  S={a.S}  K={a.K}  T={a.T}y  r={a.r:.2%}  σ={sigma:.2%}")
    print(f"Price: {opt.price():.4f}")
    for k, v in opt.greeks().items():
        print(f"  {k:<16} {v:>9.4f}")
    print(f"Put-call parity holds: {check_put_call_parity(a.S, a.K, a.T, a.r, sigma)}")
    print(f"\nCharts saved to {plot(opt)}")


if __name__ == "__main__":
    main()
