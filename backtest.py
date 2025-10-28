import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional, Literal

Side = Literal["LONG", "SHORT"]

@dataclass
class Position:
    side: Side
    entry_time: pd.Timestamp
    entry_price: float
    size: float
    stop_loss: float
    take_profit: float

def _borrow_cost_daily(annual_rate: float) -> float:
    return annual_rate / 252.0

def run_backtest(
    df_prices_signals: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    commission: float = 0.00125,
    borrow_rate_annual: float = 0.0025,
    sl_pct: float = 0.03,
    tp_pct: float = 0.06,
    exposure_frac: float = 1.0
) -> pd.DataFrame:
    df = df_prices_signals.copy().sort_index()

    # --- Normalización de precios si la escala es anormal ---
    mean_price = df["Close"].mean()
    if mean_price < 1:
        print(f"⚠️ Reescalando precios: media {mean_price:.4f} -> multiplicando x100")
        df["Close"] = df["Close"] * 100
    elif mean_price > 10000:
        print(f"⚠️ Reescalando precios: media {mean_price:.2f} -> dividiendo /1000")
        df["Close"] = df["Close"] / 1000

    prices = df["Close"].values
    signals = df["signal_pred"].values
    dates = df.index

    cash = initial_capital
    pos: Optional[Position] = None
    borrow_daily = _borrow_cost_daily(borrow_rate_annual)

    records = []

    for i in range(len(df)):
        date = dates[i]
        px = prices[i]
        sig = int(signals[i])

        # === Actualización de posición existente ===
        if pos is not None:
            # Costo de borrow diario (solo short)
            if pos.side == "SHORT":
                cash -= pos.entry_price * pos.size * borrow_daily

            # Stop Loss / Take Profit
            if pos.side == "LONG":
                if px <= pos.stop_loss or px >= pos.take_profit:
                    pnl = (px - pos.entry_price) * pos.size
                    cash += (pos.size * pos.entry_price) + pnl - (abs(pnl) * commission)
                    pos = None

            elif pos.side == "SHORT":
                if px >= pos.stop_loss or px <= pos.take_profit:
                    pnl = (pos.entry_price - px) * pos.size
                    cash += pnl - (abs(pnl) * commission)
                    pos = None

        # === Cierre por cambio de señal ===
        if pos is not None:
            current = 1 if pos.side == "LONG" else -1
            if sig != current:
                if pos.side == "LONG":
                    pnl = (px - pos.entry_price) * pos.size
                    cash += (pos.size * pos.entry_price) + pnl - (abs(pnl) * commission)
                else:
                    pnl = (pos.entry_price - px) * pos.size
                    cash += pnl - (abs(pnl) * commission)
                pos = None

        # === Apertura nueva posición ===
        if pos is None and sig != 0:
            notional = cash * exposure_frac
            size = notional / px
            if sig == 1:  # LONG
                cost = notional * (1 + commission)
                if cost <= cash:
                    cash -= cost
                    pos = Position(
                        side="LONG",
                        entry_time=date,
                        entry_price=px,
                        size=size,
                        stop_loss=px * (1 - sl_pct),
                        take_profit=px * (1 + tp_pct)
                    )
            elif sig == -1:  # SHORT
                credit = notional * (1 - commission)
                cash += credit
                pos = Position(
                    side="SHORT",
                    entry_time=date,
                    entry_price=px,
                    size=size,
                    stop_loss=px * (1 + sl_pct),
                    take_profit=px * (1 - tp_pct)
                )

        # === Mark-to-market ===
        equity = cash
        side = "FLAT"
        if pos is not None:
            if pos.side == "LONG":
                side = "LONG"
                equity += (px - pos.entry_price) * pos.size
            else:
                side = "SHORT"
                equity += (pos.entry_price - px) * pos.size

        records.append({
            "Date": date,
            "Close": px,
            "Equity": equity,
            "Cash": cash,
            "Signal": sig,
            "Side": side
        })

    return pd.DataFrame(records).set_index("Date")

