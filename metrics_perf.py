# src/metrics_perf.py

import numpy as np
import pandas as pd

def evaluate_performance(equity_df: pd.DataFrame) -> dict:
    """
    equity_df debe tener columna 'equity' ya calculada por run_backtest.
    Asumimos datos diarios.
    """
    eq = equity_df["equity"].astype(float)
    rets = eq.pct_change().dropna()

    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)

    # max drawdown
    roll_max = eq.cummax()
    dd = eq / roll_max - 1.0
    max_dd = float(dd.min())

    # win rate = % días con retorno positivo
    win_rate = float((rets > 0).mean())

    # sharpe (252 días mercado al año)
    if rets.std() == 0:
        sharpe = 0.0
    else:
        sharpe = float((rets.mean() / rets.std()) * np.sqrt(252))

    # sortino
    neg = rets[rets < 0]
    if neg.std() == 0:
        sortino = 0.0
    else:
        sortino = float((rets.mean() / neg.std()) * np.sqrt(252))

    # calmar
    if max_dd == 0:
        calmar = 0.0
    else:
        calmar = float(total_return / abs(max_dd))

    return {
        "total_return": total_return,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "final_equity": float(eq.iloc[-1]),
        "initial_equity": float(eq.iloc[0]),
    }
