"""
Finance Toolkit - web front end
===============================
One web page for all four projects, with plain-English explanations.

Run:
    pip install -r requirements.txt
    streamlit run app.py
Your browser opens at http://localhost:8501
"""
import importlib.util
import inspect
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))


def _stretch_kwargs(func):
    """Full-width option that works on both old and new Streamlit versions.
    New versions use width="stretch"; older ones use use_container_width=True."""
    param = inspect.signature(func).parameters.get("width")
    if param is not None and isinstance(param.default, str):
        return {"width": "stretch"}
    return {"use_container_width": True}


CHART_WIDE = _stretch_kwargs(st.plotly_chart)
TABLE_WIDE = _stretch_kwargs(st.dataframe)


def load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


portfolio = load_module("portfolio", "portfolio_analyzer/analyzer.py")
options = load_module("options", "options_pricing/black_scholes.py")
credit = load_module("credit", "credit_risk/credit_model.py")
sentiment = load_module("sentiment", "sentiment_analyzer/sentiment.py")

# Validated categorical palette (fixed order) + reserved status colors
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
GOOD, CRITICAL = "#0f8a3c", "#c62828"

st.set_page_config(page_title="Finance Toolkit", page_icon="📈", layout="wide")


def style(fig, height=380, y_title=None, x_title=None, pct_y=False):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0), template="plotly_white",
        yaxis_title=y_title, xaxis_title=x_title)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.07)", tickformat=".0%" if pct_y else None)
    return fig


def explain(text):
    st.caption(f"💡 {text}")


# ---------------------------------------------------------------- header
st.title("📈 Finance Toolkit")
st.write("Four finance tools in one place. Change the settings in each tab and watch "
         "the numbers and charts update. Each result has a 💡 note explaining what it means.")
st.info("Educational project, not investment advice.", icon="ℹ️")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Portfolio", "🎯 Options", "🏦 Credit risk", "📰 News sentiment"])

# ================================================================= PORTFOLIO
with tab1:
    st.header("Portfolio analyzer")
    st.write("Pick some stocks and how much of your money goes into each. "
             "See how the mix would have performed: how much it grew, how bumpy the ride was, "
             "and the worst fall along the way.")

    c1, c2, c3 = st.columns([3, 1, 1])
    tickers_txt = c1.text_input("Stock tickers (comma separated)", "AAPL, MSFT, JNJ, SPY, GLD",
                                help="Yahoo Finance symbols. SPY = S&P 500 fund, GLD = gold fund.")
    start = c2.date_input("Start date", pd.Timestamp("2020-01-01"))
    demo = c3.toggle("Demo data (offline)", value=False,
                     help="Use simulated prices if you have no internet.")
    tickers = [t.strip().upper() for t in tickers_txt.split(",") if t.strip()]

    if tickers:
        st.write("**Weights**: how much of your money goes into each stock (normalized to 100%).")
        wcols = st.columns(len(tickers))
        raw_w = np.array([wcols[i].number_input(t, 0.0, 100.0, round(100 / len(tickers), 1), 5.0,
                                                key=f"w_{t}") for i, t in enumerate(tickers)])
        risk_free = st.slider("Risk-free rate (what a savings account pays)", 0.0, 0.08, 0.02, 0.005,
                              format="%.3f")

        if raw_w.sum() == 0:
            st.warning("Give at least one stock a weight above 0.")
        else:
            weights = raw_w / raw_w.sum()

            @st.cache_data(show_spinner="Downloading prices...")
            def get_prices(tk, start, demo):
                return portfolio.load_prices(list(tk), str(start), demo)

            prices = get_prices(tuple(tickers), start, demo)
            summary, per_asset, corr, value, dd = portfolio.analyze(prices, weights, risk_free)

            st.caption(f"Period: {prices.index[0].date()} to {prices.index[-1].date()}")
            m = st.columns(5)
            m[0].metric("Total return", f"{summary['Total return']:.1%}")
            m[1].metric("Per year (CAGR)", f"{summary['Annual return (CAGR)']:.1%}")
            m[2].metric("Volatility", f"{summary['Annual volatility']:.1%}")
            m[3].metric("Sharpe ratio", f"{summary['Sharpe ratio']:.2f}")
            m[4].metric("Max drawdown", f"{summary['Max drawdown']:.1%}")
            sr = summary["Sharpe ratio"]
            verdict = "weak" if sr < 0.5 else "decent" if sr < 1 else "good" if sr < 2 else "unusually high"
            explain(f"**Per year** is the steady yearly growth that gives the same end result. "
                    f"**Volatility** is how much the value jumps around (higher = bumpier ride). "
                    f"**Sharpe ratio** = extra return per unit of risk; yours is **{verdict}**. "
                    f"**Max drawdown** is the worst drop from a peak: at one point you'd have been "
                    f"down {abs(summary['Max drawdown']):.0%}.")

            g1, g2 = st.columns(2)
            fig = go.Figure()
            fig.add_scatter(x=value.index, y=value, name="Portfolio", line=dict(color=BLUE, width=2))
            g1.plotly_chart(style(fig, y_title="Value of $1").update_layout(
                title="Growth of $1 invested", showlegend=False), **CHART_WIDE)
            g1.caption("💡 If you'd invested $1 at the start, this is what it would be worth over time.")

            fig = go.Figure()
            fig.add_scatter(x=dd.index, y=dd, fill="tozeroy", name="Drawdown",
                            line=dict(color=RED, width=1.5), fillcolor="rgba(227,73,72,0.15)")
            g2.plotly_chart(style(fig, pct_y=True).update_layout(
                title="Drawdown: how far below the last peak", showlegend=False),
                **CHART_WIDE)
            g2.caption("💡 0% means you're at an all-time high. Deep dips are the painful periods "
                       "where many investors panic and sell.")

            g3, g4 = st.columns(2)
            norm = prices / prices.iloc[0]
            fig = go.Figure()
            for i, t in enumerate(norm.columns):
                fig.add_scatter(x=norm.index, y=norm[t], name=t,
                                line=dict(color=SERIES[i % 8] if i < 8 else "#9a9893", width=1.6))
            g3.plotly_chart(style(fig, y_title="Value of $1").update_layout(
                title="Each stock on its own"), **CHART_WIDE)

            fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                                       colorscale=[[0, "#c0392b"], [0.5, "#f2f1ee"], [1, BLUE]],
                                       text=np.round(corr.values, 2), texttemplate="%{text}",
                                       hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>"))
            g4.plotly_chart(style(fig).update_layout(title="Correlation: do they move together?"),
                            **CHART_WIDE)
            g4.caption("💡 1 = always move together, 0 = unrelated, negative = move opposite. "
                       "Mixing low-correlation assets lowers risk. That's diversification.")

            with st.expander("Per-stock numbers"):
                st.dataframe(per_asset.style.format("{:.1%}"), **TABLE_WIDE)

# =================================================================== OPTIONS
with tab2:
    st.header("Options pricing (Black-Scholes)")
    st.write("An **option** is the right, but not the obligation, to buy (**call**) or sell "
             "(**put**) a stock at a fixed price (the **strike**) before a date. "
             "The Black-Scholes formula tells you what that right is worth today.")

    c1, c2, c3 = st.columns(3)
    kind = c1.radio("Option type", ["call", "put"], horizontal=True,
                    help="Call profits if the stock goes UP; put profits if it goes DOWN.")
    S = c1.number_input("Stock price today ($)", 1.0, 10_000.0, 100.0, 1.0)
    K = c2.number_input("Strike price ($)", 1.0, 10_000.0, 105.0, 1.0)
    days = c2.slider("Days until expiry", 1, 730, 180)
    sigma = c3.slider("Volatility (how jumpy the stock is)", 0.05, 1.0, 0.25, 0.01, format="%.2f")
    r = c3.slider("Interest rate", 0.0, 0.10, 0.03, 0.005, format="%.3f")
    T = days / 365

    opt = options.Option(S, K, T, r, sigma, kind)
    price = opt.price()
    g = opt.greeks()
    intrinsic = max(S - K, 0) if kind == "call" else max(K - S, 0)

    m = st.columns(6)
    m[0].metric("Option price", f"${price:.2f}")
    m[1].metric("Delta", f"{g['Delta']:.2f}")
    m[2].metric("Gamma", f"{g['Gamma']:.3f}")
    m[3].metric("Vega", f"{g['Vega']:.3f}")
    m[4].metric("Theta / day", f"{g['Theta (per day)']:.3f}")
    m[5].metric("Rho", f"{g['Rho']:.3f}")
    explain(f"The option costs **${price:.2f}**. If exercised right now it would be worth "
            f"${intrinsic:.2f}; the remaining ${price - intrinsic:.2f} is *time value*, paying for "
            f"the chance the stock moves your way. **Delta {g['Delta']:.2f}**: if the stock rises $1, "
            f"the option changes by about ${g['Delta']:.2f}. **Theta**: you lose about "
            f"${abs(g['Theta (per day)']):.3f} a day just from time passing. "
            f"**Vega**: +1% volatility adds ${g['Vega']:.3f}.")

    g1, g2 = st.columns(2)
    spots = np.linspace(K * 0.6, K * 1.4, 150)
    fig = go.Figure()
    for i, vol in enumerate(sorted({0.15, round(sigma, 2), 0.45})):
        fig.add_scatter(x=spots, y=[options.Option(s, K, T, r, vol, kind).price() for s in spots],
                        name=f"Volatility {vol:.0%}", line=dict(color=SERIES[i], width=2))
    payoff = np.maximum(spots - K, 0) if kind == "call" else np.maximum(K - spots, 0)
    fig.add_scatter(x=spots, y=payoff, name="Value at expiry", line=dict(color="#52514e", dash="dash", width=1.5))
    g1.plotly_chart(style(fig, x_title="Stock price ($)", y_title="Option price ($)").update_layout(
        title="Option price vs. stock price"), **CHART_WIDE)
    g1.caption("💡 Higher volatility = more expensive option, because big moves are more likely.")

    tdays = np.arange(days, 0, -1)
    fig = go.Figure()
    fig.add_scatter(x=tdays, y=[options.Option(S, K, d / 365, r, sigma, kind).price() for d in tdays],
                    name="Price", line=dict(color=BLUE, width=2))
    fig.update_xaxes(autorange="reversed")
    g2.plotly_chart(style(fig, x_title="Days to expiry", y_title="Option price ($)").update_layout(
        title="Time decay", showlegend=False), **CHART_WIDE)
    g2.caption("💡 Options lose value as expiry approaches, and faster near the end. "
               "That's why option buyers fight the clock.")

    with st.expander("🔍 Reverse it: find implied volatility from a market price"):
        st.write("Traders see the option's market price and ask: *what volatility is the market "
                 "assuming?* That's **implied volatility**, the market's fear gauge.")
        mp = st.number_input("Market price of the option ($)", 0.01, 10_000.0, round(price + 0.5, 2))
        try:
            iv = options.implied_vol(mp, S, K, T, r, kind)
            st.success(f"Implied volatility: **{iv:.1%}** (you entered {sigma:.0%})")
        except ValueError:
            st.error("No volatility can produce that price. It's below the option's minimum value "
                     "or unrealistically high.")

# ===================================================================== CREDIT
with tab3:
    st.header("Credit risk model")
    st.write("Banks use machine learning to predict which borrowers will **default** "
             "(fail to repay). This trains two models on 10,000 loans, then lets you choose "
             "how strict the bank should be.")

    up = st.file_uploader("Optional: upload your own loan CSV (e.g. a Kaggle credit dataset)", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        target = st.selectbox("Which column says whether the loan defaulted (1 = yes)?", df.columns,
                              index=len(df.columns) - 1)
    else:
        df = credit.make_synthetic_loans()
        target = "default"
        st.caption("Using synthetic demo loans.")

    @st.cache_resource(show_spinner="Training models...")
    def train(df, target):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, roc_curve
        from sklearn.model_selection import train_test_split
        X, y = df.drop(columns=[target]), df[target].astype(int)
        num = X.select_dtypes("number").columns.tolist()
        cat = X.select_dtypes(exclude="number").columns.tolist()
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
        out = {}
        for name, model in {"Logistic regression": LogisticRegression(max_iter=2000),
                            "Random forest": RandomForestClassifier(
                                n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=0)}.items():
            pipe = credit.build_pipeline(model, num, cat).fit(X_tr, y_tr)
            p = pipe.predict_proba(X_te)[:, 1]
            out[name] = dict(pipe=pipe, proba=p, auc=roc_auc_score(y_te, p), roc=roc_curve(y_te, p))
        return out, X_te, y_te

    try:
        models, X_te, y_te = train(df, target)
    except Exception as e:
        st.error(f"Could not train on this file: {e}")
        st.stop()

    m = st.columns(2)
    for i, (name, res) in enumerate(models.items()):
        m[i].metric(f"{name} accuracy score (AUC)", f"{res['auc']:.3f}")
    explain("**AUC** measures how well the model ranks risky borrowers above safe ones. "
            "0.5 = coin flip, 1.0 = perfect. Real bank models usually score 0.70 to 0.85.")

    best = max(models, key=lambda k: models[k]["auc"])
    proba = models[best]["proba"]
    st.subheader("🎚️ Set your lending policy")
    cutoff = st.slider("Decline anyone whose predicted chance of default is above:",
                       0.05, 0.80, 0.25, 0.01, format="%.2f")
    approved = proba <= cutoff
    m = st.columns(3)
    m[0].metric("Loans approved", f"{approved.mean():.0%}")
    m[1].metric("Default rate if you approve everyone", f"{y_te.mean():.1%}")
    m[2].metric("Default rate of approved loans", f"{y_te[approved].mean():.1%}" if approved.any() else "-",
                delta=f"{(y_te[approved].mean() - y_te.mean()) * 100:.1f} pts" if approved.any() else None,
                delta_color="inverse")
    explain("This is the bank's real trade-off. A **strict** cutoff means fewer bad loans but also "
            "turns away good customers (less business). A **loose** cutoff means more business "
            "but more losses. Move the slider and watch both change.")

    g1, g2 = st.columns(2)
    fig = go.Figure()
    for i, (name, res) in enumerate(models.items()):
        fpr, tpr, _ = res["roc"]
        fig.add_scatter(x=fpr, y=tpr, name=f"{name} (AUC {res['auc']:.3f})",
                        line=dict(color=SERIES[i], width=2))
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Random guess", line=dict(color="#9a9893", dash="dash", width=1))
    g1.plotly_chart(style(fig, x_title="Good borrowers wrongly flagged",
                          y_title="Bad borrowers caught").update_layout(
        title="ROC curve: model quality", hovermode="closest"), **CHART_WIDE)
    g1.caption("💡 The further the curve bulges to the top-left, the better the model.")

    rf = models["Random forest"]["pipe"]
    names = [n.split("__", 1)[1] for n in rf.named_steps["prep"].get_feature_names_out()]
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values().tail(10)
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    g2.plotly_chart(style(fig, x_title="Importance").update_layout(
        title="What drives default risk?", hovermode="closest"), **CHART_WIDE)
    g2.caption("💡 Which borrower details the model relies on most.")

    st.subheader("🧑 Try a single applicant")
    if up is None:
        a1, a2, a3, a4 = st.columns(4)
        applicant = pd.DataFrame([{
            "age": a1.number_input("Age", 18, 90, 35),
            "income": a1.number_input("Yearly income ($)", 0, 1_000_000, 50_000, 1000),
            "loan_amount": a2.number_input("Loan amount ($)", 500, 100_000, 15_000, 500),
            "credit_history_years": a2.number_input("Years of credit history", 0, 60, 10),
            "late_payments": a3.number_input("Past late payments", 0, 20, 0),
            "employment": a3.selectbox("Employment", ["employed", "self-employed", "unemployed"]),
            "purpose": a4.selectbox("Loan purpose", ["debt consolidation", "home", "car", "education", "medical"]),
            "debt_to_income": a4.slider("Debt-to-income ratio", 0.0, 0.8, 0.2, 0.01),
        }])
        p = models[best]["pipe"].predict_proba(applicant)[0, 1]
        score = int(credit.to_credit_score(np.array([p]))[0])
        ok = p <= cutoff
        c1, c2 = st.columns(2)
        c1.metric("Chance of default", f"{p:.1%}")
        c2.metric("Credit score", score)
        (st.success if ok else st.error)(f"{'✅ APPROVE' if ok else '❌ DECLINE'}: predicted default chance "
                                         f"{p:.1%} is {'below' if ok else 'above'} your {cutoff:.0%} cutoff.")
    else:
        st.caption("Single-applicant form is available for the demo data.")

# ================================================================== SENTIMENT
with tab4:
    st.header("News sentiment analyzer")
    st.write("Does good news make a stock go up the next day? This scores each headline from "
             "**-1 (negative)** to **+1 (positive)** by counting finance words like *beats*, *surge*, "
             "*downgrade* or *lawsuit*, then checks it against the next day's price move.")

    st.subheader("✍️ Score your own headline")
    h = st.text_input("Type a headline", "Tesla beats earnings expectations as sales surge")
    s = sentiment.score_headline(h)
    label = "Positive 🟢" if s > 0 else "Negative 🔴" if s < 0 else "Neutral ⚪"
    st.metric("Sentiment", f"{s:+.2f}", label, delta_color="off")
    explain("Try adding 'not' or swapping 'beats' for 'misses' and watch the score change.")

    st.subheader("📈 Does sentiment predict returns?")
    up = st.file_uploader("Optional: upload headlines CSV (columns: date, ticker, headline)", type="csv",
                          key="sent_up")
    if up is not None:
        headlines = pd.read_csv(up, parse_dates=["date"])
        ticker = headlines["ticker"].iloc[0]
        headlines = headlines[headlines["ticker"] == ticker].copy()
        try:
            prices = sentiment.load_prices(ticker, headlines["date"].min(), headlines["date"].max())
        except Exception as e:
            st.error(f"Could not download prices for {ticker}: {e}")
            st.stop()
    else:
        headlines, prices = sentiment.demo_data()
        ticker = "DEMO"
        st.caption("Using synthetic demo headlines and prices.")

    headlines, df = sentiment.analyze(headlines, prices)
    from scipy.stats import pearsonr
    corr_r, pval = pearsonr(df["sentiment"], df["next_day_return"])
    strat = (df["sentiment"] > 0) * df["next_day_return"]
    curve = pd.DataFrame({"Buy & hold": (1 + df["next_day_return"]).cumprod(),
                          "Only hold after good news": (1 + strat).cumprod()})

    m = st.columns(4)
    m[0].metric("Days analyzed", len(df))
    m[1].metric("Correlation", f"{corr_r:+.3f}")
    m[2].metric("After good-news days", f"{df[df.sentiment > 0]['next_day_return'].mean():+.2%}")
    m[3].metric("After bad-news days", f"{df[df.sentiment < 0]['next_day_return'].mean():+.2%}")
    sig = "statistically significant (p < 0.05)" if pval < 0.05 else "**not** statistically significant: could just be luck"
    explain(f"Correlation runs from -1 to +1; 0 means no link. Here it's {corr_r:+.3f}, which is {sig}. "
            "In real markets, news gets priced in within seconds, so next-day signals are usually tiny.")

    g1, g2 = st.columns(2)
    fig = go.Figure()
    fig.add_scatter(x=df["sentiment"], y=df["next_day_return"], mode="markers", name="Day",
                    marker=dict(color=BLUE, size=8, opacity=0.55, line=dict(color="white", width=1)),
                    hovertemplate="Sentiment %{x:+.2f}<br>Next day %{y:+.2%}<extra></extra>")
    mfit, bfit = np.polyfit(df["sentiment"], df["next_day_return"], 1)
    fig.add_scatter(x=[-1, 1], y=[bfit - mfit, bfit + mfit], name="Trend",
                    line=dict(color=ORANGE, width=2))
    g1.plotly_chart(style(fig, x_title="Daily news sentiment", y_title="Next-day return",
                          pct_y=True).update_layout(title="Sentiment vs. next-day return",
                                                    hovermode="closest"), **CHART_WIDE)
    g1.caption("💡 Each dot is one day. An upward trend line means good news tends to be followed by gains.")

    fig = go.Figure()
    for i, c in enumerate(curve.columns):
        fig.add_scatter(x=curve.index, y=curve[c], name=c, line=dict(color=SERIES[i], width=2))
    g2.plotly_chart(style(fig, y_title="Value of $1").update_layout(
        title="Strategy test: growth of $1"), **CHART_WIDE)
    g2.caption("💡 A simple trading rule built on the signal. It ignores trading fees, which "
               "would eat into a strategy that trades this often.")

    with st.expander("All scored headlines"):
        st.dataframe(headlines[["date", "headline", "sentiment"]].sort_values("date", ascending=False),
                     **TABLE_WIDE, hide_index=True)
