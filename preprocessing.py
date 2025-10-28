# src/preprocessing.py
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict
from src.config import PROCESSED_DIR, TARGET_HORIZON, UP_TH, DOWN_TH

# ----- feature generators (adaptado de tu compa) -----

EMA_WINDOWS = [5, 10, 20, 50]
SMA_WINDOWS = [5, 20, 50]
ROC_WINDOWS = [1, 4, 12, 24]
RSI_WINDOWS = [7, 14]
BB_WINDOW = 20
ATR_WINDOW = 14
ADX_WINDOW = 14
CCI_WINDOW = 20
MOM_WINDOWS = [4, 12, 24]
VOL_SMA_WINDOWS = [10, 24, 72]

def _add_basic_returns(df: pd.DataFrame) -> pd.DataFrame:
    df["ret_1"] = df["Close"].pct_change()
    df["logret_1"] = np.log(df["Close"]).diff()
    df["rng_hl"] = (df["High"] - df["Low"]) / df["Close"]
    df["rng_oc"] = (df["Close"] - df["Open"]) / df["Open"]
    return df

def _ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False, min_periods=n).mean()

def _sma(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=n).mean()

def _std(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=n).std()

def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - prev_close).abs()
    tr3 = (df["Low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    return _true_range(df).rolling(n, min_periods=n).mean()

def _rsi(series: pd.Series, n: int = 14) -> pd.Series:
    diff = series.diff()
    up = diff.clip(lower=0)
    down = -diff.clip(upper=0)
    roll_up = up.ewm(alpha=1/n, adjust=False).mean()
    roll_down = down.ewm(alpha=1/n, adjust=False).mean()
    rs = roll_up / (roll_down + 1e-12)
    return 100 - (100 / (1 + rs))

def _macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_f = _ema(series, fast)
    ema_s = _ema(series, slow)
    macd = ema_f - ema_s
    sig = _ema(macd, signal)
    hist = macd - sig
    return macd, sig, hist

def _stoch(df: pd.DataFrame, k=14, d=3):
    low_k = df["Low"].rolling(k, min_periods=k).min()
    high_k = df["High"].rolling(k, min_periods=k).max()
    k_fast = 100 * (df["Close"] - low_k) / (high_k - low_k + 1e-12)
    d_slow = k_fast.rolling(d, min_periods=d).mean()
    return k_fast, d_slow

def _roc(series: pd.Series, n: int) -> pd.Series:
    return series.pct_change(n).replace([np.inf, -np.inf], np.nan)

def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """
    Calcula el Average Directional Index (ADX).
    Corrige arrays 2D (4060,1) -> 1D (4060,) para evitar ValueError.
    """
    up_move = df["High"].diff().values
    down_move = -df["Low"].diff().values

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = _true_range(df)
    atr = tr.ewm(alpha=1/n, adjust=False).mean()

    # 🔽 aseguramos que sean vectores 1D
    plus_dm = np.ravel(plus_dm)
    minus_dm = np.ravel(minus_dm)

    plus_di = 100 * (
        pd.Series(plus_dm, index=df.index)
        .ewm(alpha=1/n, adjust=False)
        .mean()
        / (atr + 1e-12)
    )

    minus_di = 100 * (
        pd.Series(minus_dm, index=df.index)
        .ewm(alpha=1/n, adjust=False)
        .mean()
        / (atr + 1e-12)
    )

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)) * 100
    adx = dx.ewm(alpha=1/n, adjust=False).mean()

    return adx


def _cci(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    sma = tp.rolling(n, min_periods=n).mean()
    mad = (tp - sma).abs().rolling(n, min_periods=n).mean()
    return (tp - sma) / (0.015 * (mad + 1e-12))

def _obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0.0)
    return (direction * df["Volume"]).cumsum()

def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera >20 features: momentum, volatilidad, volumen. Limpia NaN/inf.
    """
    df = df.copy()
    df = _add_basic_returns(df)

    # medias móviles y EMAs
    for n in EMA_WINDOWS:
        df[f"ema_{n}"] = _ema(df["Close"], n)
    for n in SMA_WINDOWS:
        df[f"sma_{n}"] = _sma(df["Close"], n)

    # MACD
    macd, macd_sig, macd_hist = _macd(df["Close"])
    df["macd"] = macd
    df["macd_sig"] = macd_sig
    df["macd_hist"] = macd_hist

    # RSI
    for n in RSI_WINDOWS:
        df[f"rsi_{n}"] = _rsi(df["Close"], n)

    # Stochastic
    k_fast, d_slow = _stoch(df, k=14, d=3)
    df["stoch_k"] = k_fast
    df["stoch_d"] = d_slow

    # Volatilidad, bandas, ATR
    df["atr_14"] = _atr(df, ATR_WINDOW)
    ma_bb = _sma(df["Close"], BB_WINDOW)
    std_bb = _std(df["Close"], BB_WINDOW)
    df["bb_mid"] = ma_bb
    df["bb_up"] = ma_bb + 2 * std_bb
    df["bb_low"] = ma_bb - 2 * std_bb
    df["zscore_20"] = (df["Close"] - ma_bb) / (std_bb + 1e-12)

    # ADX / CCI
    df["adx_14"] = _adx(df, ADX_WINDOW)
    df["cci_20"] = _cci(df, CCI_WINDOW)

    # Momentum y ROC
    for n in MOM_WINDOWS:
        df[f"mom_{n}"] = df["Close"].diff(n)
    for n in ROC_WINDOWS:
        df[f"roc_{n}"] = _roc(df["Close"], n)
        df[f"vol_roc_{n}"] = _roc(df["Volume"], n)

    # OBV y volumen
    df["obv"] = _obv(df)
    for n in VOL_SMA_WINDOWS:
        df[f"vol_sma_{n}"] = _sma(df["Volume"], n)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    return df

def make_targets(df: pd.DataFrame,
                 horizon: int = 10,
                 up_th: float = 0.02,
                 down_th: float = -0.02) -> pd.DataFrame:
    """
    Genera etiquetas de tendencia robustas usando promedio móvil futuro.
    Evita el ruido intradía y da señales más consistentes.
    """
    df = df.copy()

    # Suavizamos la serie de precios
    df["Close_smooth"] = df["Close"].rolling(3).mean().fillna(df["Close"])

    # Promedio del precio futuro en ventana (suaviza movimientos erráticos)
    df["future_avg"] = df["Close_smooth"].shift(-horizon).rolling(horizon).mean()

    # Retorno sobre ese promedio
    future_ret = (df["future_avg"] / df["Close_smooth"]) - 1.0

    # Etiquetas
    df["target"] = 0
    df.loc[future_ret > up_th, "target"] = 1
    df.loc[future_ret < down_th, "target"] = -1

    df.dropna(inplace=True)
    return df

def chronological_split(df: pd.DataFrame, train_frac=0.6, val_frac=0.2):
    """
    Split temporal 60% / 20% / 20% sin fuga de futuro.
    """
    n = len(df)
    n_train = int(n * train_frac)
    n_val   = int(n * (train_frac + val_frac))
    train = df.iloc[:n_train].copy()
    val   = df.iloc[n_train:n_val].copy()
    test  = df.iloc[n_val:].copy()
    return train, val, test

def scale_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    StandardScaler entrenado en train, aplicado a val/test.
    Devuelve (X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_cols)
    """
    from sklearn.preprocessing import StandardScaler
    feature_cols = [c for c in train.columns if c not in ["target","Symbol"]]
    scaler = StandardScaler()
    scaler.fit(train[feature_cols])

    def _transform(df_):
        X = pd.DataFrame(
            scaler.transform(df_[feature_cols]),
            index=df_.index,
            columns=feature_cols
        )
        y = df_["target"]

        # 🔽 Aseguramos que y sea 1D y no DataFrame
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        y = pd.Series(np.array(y).ravel(), index=df_.index, name="target")
        return X, y

    X_train, y_train = _transform(train)
    X_val,   y_val   = _transform(val)
    X_test,  y_test  = _transform(test)

    return X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols


def save_processed(
    X_train, y_train, X_val, y_val, X_test, y_test,
    scaler, feature_cols
):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # tabulares escalados
    X_train.to_parquet(PROCESSED_DIR / "X_train.parquet")
    X_val.to_parquet(PROCESSED_DIR / "X_val.parquet")
    X_test.to_parquet(PROCESSED_DIR / "X_test.parquet")
    y_train.to_csv(PROCESSED_DIR / "y_train.csv")
    y_val.to_csv(PROCESSED_DIR / "y_val.csv")
    y_test.to_csv(PROCESSED_DIR / "y_test.csv")

    # guardamos scaler stats
    # (opcional: podrías serializar con joblib)
    scaler_stats = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "cols": feature_cols
    }
    import json
    with open(PROCESSED_DIR / "scaler_stats.json","w") as f:
        json.dump(scaler_stats, f, indent=2)

def end_to_end_prepare(df_raw: pd.DataFrame):
    """
    Pipeline de preprocesamiento:
    yfinance df -> engineered features -> target -> splits -> scaling -> guardado
    Devuelve también los splits escalados en memoria.
    """
    feat = build_feature_frame(df_raw)
    labeled = make_targets(feat)
    train, val, test = chronological_split(labeled)
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols = scale_splits(train, val, test)
    save_processed(X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols)
    # === NUEVO: también devolvemos el precio de cierre del test ===
    test_close = test["Close"] if "Close" in test.columns else df.loc[test.index, "Close"]
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols, test_close

