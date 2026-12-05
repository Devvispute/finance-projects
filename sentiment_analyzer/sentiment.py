"""
Financial News Sentiment Analyzer
=================================
Scores headlines as positive / negative with a finance-specific word list
(in the spirit of the Loughran-McDonald dictionary), aggregates sentiment
per day, and tests whether it lines up with the stock's next-day return.

Input CSV columns: date, ticker, headline
  * Real: collect headlines (e.g. from a news API or RSS feed) into that format.
  * Demo: with no --data, synthetic headlines and prices are generated.

Usage:
    python sentiment.py
    python sentiment.py --data my_headlines.csv
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")

POSITIVE = {
    "beat", "beats", "surge", "surges", "soar", "soars", "record", "growth", "upgrade",
    "upgraded", "profit", "profits", "strong", "gain", "gains", "rally", "rallies",
    "outperform", "raises", "raised", "bullish", "expands", "expansion", "dividend",
    "buyback", "approval", "approved", "partnership", "exceeds", "tops", "robust", "rebound",
}
NEGATIVE = {
    "miss", "misses", "plunge", "plunges", "drop", "drops", "fall", "falls", "loss",
    "losses", "downgrade", "downgraded", "weak", "lawsuit", "probe", "investigation",
    "recall", "layoffs", "cuts", "cut", "bearish", "decline", "declines", "warning",
    "warns", "bankruptcy", "fraud", "slump", "slumps", "default", "fine", "fined", "delay",
}
NEGATORS = {"not", "no", "never", "without", "fails", "failed"}


def score_headline(text):
    """Score in [-1, 1]: (positive - negative) / matched words, with simple negation."""
    words = re.findall(r"[a-z']+", text.lower())
    pos = neg = 0
    for i, w in enumerate(words):
        polarity = (w in POSITIVE) - (w in NEGATIVE)
        if polarity and any(x in NEGATORS for x in words[max(0, i - 2):i]):
            polarity = -polarity
        pos += polarity > 0
        neg += polarity < 0
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def demo_data(ticker="DEMO", days=250, seed=3):
    """Synthetic headlines whose tone weakly predicts the next day's return."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    good = ["{t} beats earnings expectations", "{t} shares surge on record sales",
            "Analysts upgrade {t} after strong quarter", "{t} raises dividend and announces buyback",
            "{t} wins regulatory approval for new product", "{t} expands partnership, growth outlook robust"]
    bad = ["{t} misses revenue estimates", "{t} shares plunge after profit warning",
           "Analysts downgrade {t} on weak demand", "{t} faces lawsuit over product recall",
           "{t} announces layoffs as sales decline", "Regulators open probe into {t}"]
    neutral = ["{t} to present at industry conference", "{t} names new board member",
               "{t} schedules quarterly results call"]

    rows, tone = [], []
    for d in dates:
        day_tone = rng.normal(0, 1)
        tone.append(day_tone)
        for _ in range(rng.integers(1, 4)):
            r = rng.random()
            pool = good if r < 0.45 + 0.35 * np.tanh(day_tone) else bad if r < 0.8 else neutral
            rows.append((d, ticker, rng.choice(pool).format(t=ticker)))
    headlines = pd.DataFrame(rows, columns=["date", "ticker", "headline"])

    rets = 0.0003 + 0.007 * np.array(tone) + rng.normal(0, 0.015, days)
    next_day = np.roll(rets, 1)  # today's news shows up in tomorrow's return
    prices = pd.Series(100 * np.cumprod(1 + next_day), index=dates, name=ticker)
    return headlines, prices


def load_prices(ticker, start, end):
    import yfinance as yf
    p = yf.download(ticker, start=start, end=end + pd.Timedelta(days=5),
                    auto_adjust=True, progress=False)["Close"]
    return p.squeeze()


def analyze(headlines, prices):
    headlines["sentiment"] = headlines["headline"].apply(score_headline)
    daily = headlines.groupby("date")["sentiment"].mean().rename("sentiment")
    rets = prices.pct_change().shift(-1).rename("next_day_return")  # return of the NEXT day
    df = pd.concat([daily, rets], axis=1, join="inner").dropna()
    return headlines, df


def main():
    p = argparse.ArgumentParser(description="Headline sentiment vs. returns")
    p.add_argument("--data", help="CSV with columns date, ticker, headline")
    a = p.parse_args()

    if a.data:
        headlines = pd.read_csv(a.data, parse_dates=["date"])
        ticker = headlines["ticker"].iloc[0]
        headlines = headlines[headlines["ticker"] == ticker]
        prices = load_prices(ticker, headlines["date"].min(), headlines["date"].max())
    else:
        headlines, prices = demo_data()
        ticker = "DEMO"
        print("Using synthetic demo headlines and prices.\n")

    headlines, df = analyze(headlines, prices)

    print("Sample scored headlines:")
    for _, r in headlines.sample(6, random_state=1).iterrows():
        print(f"  {r.sentiment:+.2f}  {r.headline}")

    r, pval = pearsonr(df["sentiment"], df["next_day_return"])
    pos = df[df.sentiment > 0]["next_day_return"].mean()
    neg = df[df.sentiment < 0]["next_day_return"].mean()
    print(f"\nDays analyzed: {len(df)}")
    print(f"Correlation of sentiment with next-day return: {r:+.3f} (p = {pval:.4f})")
    print(f"Avg next-day return after positive days: {pos:+.3%}")
    print(f"Avg next-day return after negative days: {neg:+.3%}")

    # Toy strategy: hold the stock the next day only when today's news was positive
    strat = (df["sentiment"] > 0) * df["next_day_return"]
    curve = pd.DataFrame({"Buy & hold": (1 + df["next_day_return"]).cumprod(),
                          "Long on positive news": (1 + strat).cumprod()})
    print(f"Buy & hold: {curve.iloc[-1, 0] - 1:+.1%}   Sentiment strategy: {curve.iloc[-1, 1] - 1:+.1%}")

    os.makedirs(OUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].scatter(df["sentiment"], df["next_day_return"] * 100, alpha=0.5, s=18)
    m, b = np.polyfit(df["sentiment"], df["next_day_return"] * 100, 1)
    xs = np.linspace(-1, 1, 10)
    axes[0].plot(xs, m * xs + b, color="#c0392b")
    axes[0].set(title=f"{ticker}: sentiment vs. next-day return (r = {r:+.2f})",
                xlabel="Daily headline sentiment", ylabel="Next-day return (%)")
    curve.plot(ax=axes[1])
    axes[1].set_title("Growth of $1 (ignores trading costs)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    chart = os.path.join(OUT_DIR, "sentiment_vs_returns.png")
    fig.savefig(chart, dpi=120)
    headlines.to_csv(os.path.join(OUT_DIR, "scored_headlines.csv"), index=False)
    print(f"\nCharts saved to {chart}")


if __name__ == "__main__":
    main()
