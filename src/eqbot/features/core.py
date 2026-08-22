"""Feature primitives. Pure functions over a bar frame, no I/O, no state.

Everything downstream (regime, both strategies, the tuner) reads these, so
they are the one place a definition can be wrong in every module at once.
Kept pure precisely so they are trivially testable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vwap(df: pd.DataFrame) -> pd.Series:
    """Session VWAP. Expects columns high/low/close/volume, one session only."""
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    cum_vol = df["volume"].cumsum().replace(0, np.nan)
    return (typical * df["volume"]).cumsum() / cum_vol


def vwap_zscore(df: pd.DataFrame, window: int = 30) -> pd.Series:
    """How stretched price is from VWAP, in rolling standard deviations.

    This is the Strategy B trigger. Rolling rather than session-wide so a
    calm morning does not make a violent afternoon look ordinary.
    """
    dev = df["close"] - vwap(df)
    sd = dev.rolling(window, min_periods=max(5, window // 3)).std()
    return dev / sd.replace(0, np.nan)


def relative_volume(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Current bar volume against its own recent average."""
    avg = df["volume"].rolling(window, min_periods=max(3, window // 4)).mean()
    return df["volume"] / avg.replace(0, np.nan)


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=2).mean()


def atr_pct(df: pd.DataFrame, window: int = 14) -> pd.Series:
    return 100.0 * atr(df, window) / df["close"].replace(0, np.nan)


def adx(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Directional strength. Used only to separate trend from chop."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = atr(df, window).replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).rolling(window).mean() / tr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).rolling(window).mean() / tr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(window, min_periods=2).mean()


def opening_range(df: pd.DataFrame, minutes: int = 30) -> tuple[float, float]:
    """High/low of the first N minutes of the session frame passed in."""
    head = df.head(minutes)
    if head.empty:
        return (float("nan"), float("nan"))
    return float(head["high"].max()), float(head["low"].min())


def move_bps(a: float, b: float) -> float:
    """Signed move from a to b in basis points."""
    if not a:
        return 0.0
    return 10_000.0 * (b - a) / a
