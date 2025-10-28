# src/backtesting.py
import pandas as pd
from dataclasses import dataclass
from .config import COMMISSION, CAPITAL_INICIAL, MAX_EXPOSURE_USD

@dataclass
class Operation:
    time: pd.Timestamp
    price: float
    stop_loss: float
    take_profit: float
    n_shares: float
    type: str  # "LONG" o "SHORT"

def _portfolio_value(cash, longs, shorts, price, com):
    val = cash
    for pos in longs:
        val += price * pos.n_shares
    for pos in shorts:
        val += (pos.price - price) * pos.n_shares * (1 - com)
    return val

def backtest(
    data: pd.DataFrame,
    SL: float,
    TP: float,
    N: float,
    COM: float = COMMISSION,
    capital_inicial: float = CAPITAL_INICIAL
) -> pd.DataFrame:
    """
    data debe tener:
      - 'Close'
      - 'Date'
      - 'signal' en {-1,0,1}
    """
    df = data.copy()
    cash = capital_inicial
    longs, shorts = [], []
    equity_curve = []

    for _, row in df.iterrows():
        price = float(row["Close"])
        signal = int(row.get("signal", 0))

        # cerrar largos
        for pos in longs.copy():
            if price <= pos.stop_loss or price >= pos.take_profit:
                cash += price * pos.n_shares * (1 - COM)
                longs.remove(pos)

        # cerrar cortos
        for pos in shorts.copy():
            if price >= pos.stop_loss or price <= pos.take_profit:
                pnl = (pos.price - price) * pos.n_shares * (1 - COM)
                cash += pnl
                shorts.remove(pos)

        # abrir nueva posición solo si no hay posición activa
        if not longs and not shorts:
            max_btc = MAX_EXPOSURE_USD / price
            qty = N * max_btc

            if signal == 1 and cash >= qty * price * (1 + COM):
                longs.append(Operation(
                    time=row["Date"],
                    price=price,
                    stop_loss=price * (1 - SL),
                    take_profit=price * (1 + TP),
                    n_shares=qty,
                    type="LONG"
                ))
                cash -= qty * price * (1 + COM)

            elif signal == -1 and cash >= qty * price * (1 + COM):
                shorts.append(Operation(
                    time=row["Date"],
                    price=price,
                    stop_loss=price * (1 + SL),
                    take_profit=price * (1 - TP),
                    n_shares=qty,
                    type="SHORT"
                ))
                cash -= qty * price * (1 + COM)

        equity_curve.append(_portfolio_value(cash, longs, shorts, price, COM))

    # cierre final
    last_price = df["Close"].iloc[-1]
    for pos in longs:
        cash += last_price * pos.n_shares * (1 - COM)
    for pos in shorts:
        pnl = (pos.price - last_price) * pos.n_shares * (1 - COM)
        cash += pnl

    df["equity"] = equity_curve
    return df
