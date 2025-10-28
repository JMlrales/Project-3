# src/data_yfinance.py
import yfinance as yf
import pandas as pd

def get_data(ticker: str, period: str = "15y", interval: str = "1d") -> pd.DataFrame:
    """
    Descarga datos OHLCV con yfinance.
    Output columnas: ['Date','Open','High','Low','Close','Adj_Close','Volume']
    """
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        raise ValueError(f"No se encontraron datos para {ticker}")
    df = df.dropna()
    return df
