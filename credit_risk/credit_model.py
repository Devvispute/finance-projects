"""
Credit Risk Model
=================
Predicts the probability that a borrower defaults, compares logistic
regression with a random forest, and turns probabilities into a simple
credit score and approve/decline policy.

Data:
  * Real: download the "Give Me Some Credit" or "Credit Risk Dataset" CSV from
    Kaggle and pass it with --data plus --target (name of the default column).
  * Demo: with no --data, a realistic synthetic loan book is generated.

Usage:
    python credit_model.py
    python credit_model.py --data credit_risk_dataset.csv --target loan_status
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def make_synthetic_loans(n=10_000, seed=7):
    """Synthetic borrowers whose default risk depends on sensible drivers."""
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    income = np.round(rng.lognormal(10.8, 0.5, n), -2)
    loan_amount = np.round(rng.uniform(1_000, 40_000, n), -2)
    credit_history_years = np.clip(age - 20 - rng.integers(0, 10, n), 0, None)
    late_payments = rng.poisson(0.6, n)
    employment = rng.choice(["employed", "self-employed", "unemployed"], n, p=[0.75, 0.18, 0.07])
    purpose = rng.choice(["debt consolidation", "home", "car", "education", "medical"], n)
    debt_to_income = np.round(rng.beta(2, 5, n) * 0.8, 3)
    loan_to_income = loan_amount / income

    logit = (-3.0 + 2.2 * loan_to_income + 3.0 * debt_to_income + 0.55 * late_payments
             - 0.04 * credit_history_years + 1.1 * (employment == "unemployed")
             + 0.3 * (employment == "self-employed") + 0.25 * (purpose == "medical")
             + rng.normal(0, 0.5, n))
    default = rng.random(n) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame({
        "age": age, "income": income, "loan_amount": loan_amount,
        "credit_history_years": credit_history_years, "late_payments": late_payments,
        "employment": employment, "purpose": purpose, "debt_to_income": debt_to_income,
        "default": default.astype(int),
    })
    # Real data is messy: knock out some values for the imputer to handle.
    df.loc[rng.random(n) < 0.03, "income"] = np.nan
    return df


def build_pipeline(model, num_cols, cat_cols):
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    return Pipeline([("prep", pre), ("model", model)])


def to_credit_score(pd_default, base=600, pdo=50, base_odds=20):
    """Map default probability to a FICO-style score (higher = safer).
    `pdo` = points to double the odds of repaying."""
    odds = (1 - pd_default) / np.clip(pd_default, 1e-6, None)
    return np.round(base + pdo * np.log2(odds / base_odds)).astype(int)


def main():
    p = argparse.ArgumentParser(description="Credit default model")
    p.add_argument("--data", help="CSV file with loan data")
    p.add_argument("--target", default="default", help="column with 1 = default")
    p.add_argument("--cutoff", type=float, default=0.25,
                   help="decline loans with predicted default probability above this")
    a = p.parse_args()

    df = pd.read_csv(a.data) if a.data else make_synthetic_loans()
    print(f"Loaded {len(df):,} loans, default rate {df[a.target].mean():.1%}"
          + ("" if a.data else " (synthetic demo data)"))

    X, y = df.drop(columns=[a.target]), df[a.target]
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

    models = {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                n_jobs=-1, random_state=0),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, (ax_roc, ax_imp) = plt.subplots(1, 2, figsize=(13, 5))
    fitted = {}
    for name, model in models.items():
        pipe = build_pipeline(model, num_cols, cat_cols).fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, proba)
        fpr, tpr, _ = roc_curve(y_te, proba)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
        fitted[name] = (pipe, proba, auc)
        print(f"\n=== {name}: ROC AUC {auc:.3f} (Gini {2 * auc - 1:.3f}), flagged at p > {a.cutoff:.0%} ===")
        print(classification_report(y_te, (proba > a.cutoff).astype(int), digits=3))
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
    ax_roc.set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    ax_roc.legend()

    best = max(fitted, key=lambda k: fitted[k][2])
    pipe, proba, _ = fitted[best]

    # Feature importance from the random forest
    rf = fitted["Random forest"][0]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values()
    imp.index = [i.split("__", 1)[1] for i in imp.index]
    imp.tail(12).plot.barh(ax=ax_imp, color="#2a6f97")
    ax_imp.set_title("What drives default risk (random forest)")
    for ax in (ax_roc, ax_imp):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    chart = os.path.join(OUT_DIR, "credit_model.png")
    fig.savefig(chart, dpi=120)

    # Business view: what happens if we decline everyone above the cutoff?
    approved = proba <= a.cutoff
    print(f"=== Lending policy with {best}, cutoff {a.cutoff:.0%} ===")
    print(f"  Approval rate:              {approved.mean():.1%}")
    print(f"  Default rate if approve all: {y_te.mean():.1%}")
    print(f"  Default rate of approved:    {y_te[approved].mean():.1%}")

    scored = X_te.copy()
    scored["prob_default"] = proba.round(4)
    scored["credit_score"] = to_credit_score(proba)
    scored["decision"] = np.where(approved, "approve", "decline")
    scored["actual_default"] = y_te.values
    out_csv = os.path.join(OUT_DIR, "scored_applicants.csv")
    scored.to_csv(out_csv, index=False)
    print(f"\nScored applicants saved to {out_csv}\nCharts saved to {chart}")


if __name__ == "__main__":
    main()
