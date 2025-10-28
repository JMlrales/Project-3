# src/optimize_strategy.py
import numpy as np
import optuna
import mlflow
from .backtesting import backtest
from .metrics_trading import calmar_ratio

def objective(trial, df_with_signals):
    SL = trial.suggest_float('stop_loss', 0.02, 0.05)
    TP = trial.suggest_float('take_profit', 0.04, 0.15)
    N  = trial.suggest_float('n_factor', 0.1, 1.0)

    chunks = np.array_split(df_with_signals, 5)
    calmars = []
    for chunk in chunks:
        try:
            bt = backtest(chunk, SL=SL, TP=TP, N=N)
            c = calmar_ratio(bt["equity"])
            calmars.append(c)
        except Exception:
            calmars.append(-5)

    score = float(np.median(calmars))

    with mlflow.start_run(nested=True):
        mlflow.log_params({"stop_loss": SL, "take_profit": TP, "n_factor": N})
        mlflow.log_metric("median_calmar", score)

    return score
