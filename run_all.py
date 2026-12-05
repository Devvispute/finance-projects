"""Run all four projects one after another."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "portfolio_analyzer/analyzer.py",
    "options_pricing/black_scholes.py",
    "credit_risk/credit_model.py",
    "sentiment_analyzer/sentiment.py",
]

for script in SCRIPTS:
    print("\n" + "=" * 70 + f"\n{script}\n" + "=" * 70)
    subprocess.run([sys.executable, os.path.join(ROOT, script)], check=False)
