# src/metrics_trading.py
import numpy as np

def calmar_ratio(equity, periods_per_year=252):
    eq = equity.dropna()
    if len(eq) < 2: return 0.0
    r = eq.pct_change().dropna()
    cum_ret = (1 + r).prod() - 1
    roll_max = eq.cummax()
    dd = eq / roll_max - 1
    max_dd = abs(dd.min())
    ann_ret = (1 + cum_ret) ** (periods_per_year / len(r)) - 1
    return 0.0 if max_dd == 0 else ann_ret / max_dd

def sharpe_ratio(equity, periods_per_year=252*24):
    r = equity.pct_change().dropna()
    if r.std() == 0: return 0.0
    return (r.mean() / r.std()) * np.sqrt(periods_per_year)

def sortino_ratio(equity, periods_per_year=252*24):
    r = equity.pct_change().dropna()
    neg = r[r < 0]
    if neg.std() == 0: return 0.0
    return (r.mean() / neg.std()) * np.sqrt(periods_per_year)

def max_drawdown(equity):
    roll_max = equity.cummax()
    dd = equity / roll_max - 1
    return dd.min()

def win_rate(equity):
    r = equity.pct_change().dropna()
    return (r > 0).sum() / len(r)
