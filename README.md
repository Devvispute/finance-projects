# Python Finance Projects

Four finance tools in Python, from classic portfolio math to machine learning.
Every project runs **offline in demo mode** (simulated data) and switches to real data when you're online or supply a dataset.

| Folder | What it does | Key concepts |
|---|---|---|
| `portfolio_analyzer/` | Downloads stock prices and measures a portfolio | Returns, CAGR, volatility, Sharpe ratio, max drawdown, correlation |
| `options_pricing/` | Prices options with Black-Scholes | Greeks, implied volatility, put-call parity, time decay |
| `credit_risk/` | Predicts loan defaults and sets a lending policy | Logistic regression vs. random forest, ROC AUC / Gini, credit scores |
| `sentiment_analyzer/` | Scores news headlines and tests them against returns | NLP lexicon scoring, correlation, a simple trading backtest |

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Web app (easiest way to explore)

```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501 with one tab per tool: sliders, interactive charts,
and a plain-English note under every result.

## Run from the command line

```bash
python run_all.py                       # runs all four, charts go to each */output/ folder

python portfolio_analyzer/analyzer.py --tickers AAPL MSFT NVDA SPY --weights 0.3 0.3 0.2 0.2
python portfolio_analyzer/analyzer.py --demo          # offline

python options_pricing/black_scholes.py --S 100 --K 105 --T 0.5 --r 0.03 --sigma 0.25 --type put
python options_pricing/black_scholes.py --market-price 6.10   # solve for implied volatility

python credit_risk/credit_model.py                    # synthetic loan book
python credit_risk/credit_model.py --data credit_risk_dataset.csv --target loan_status --cutoff 0.3

python sentiment_analyzer/sentiment.py                # synthetic headlines
python sentiment_analyzer/sentiment.py --data my_headlines.csv   # columns: date,ticker,headline
```

### Real data sources
- **Prices:** `yfinance` (Yahoo Finance), downloaded automatically.
- **Credit:** search Kaggle for "Credit Risk Dataset" or "Give Me Some Credit". Point `--target` at the default column (1 = default).
- **Headlines:** any news API or RSS feed, saved as `date,ticker,headline`.

## Notes on the demo data
The demo data is simulated, so the numbers it prints are illustrative, not market facts.
The sentiment demo deliberately builds in a weak signal so you can see the method work. With real headlines, expect much weaker (often zero) predictive power.

## Ideas to extend
- **Portfolio:** add an efficient-frontier optimizer (`scipy.optimize.minimize`) or a benchmark comparison against SPY.
- **Options:** add a binomial tree for American options, or plot an implied-volatility smile from real option chains (`yf.Ticker("AAPL").option_chain()`).
- **Credit:** try XGBoost or LightGBM, tune hyperparameters, and add SHAP values to explain individual decisions.
- **Sentiment:** swap the word list for FinBERT (`transformers`), include trading costs, and test over many tickers.
- **All:** wrap them in a Streamlit dashboard (`pip install streamlit`).

*Educational project, not investment advice.*
