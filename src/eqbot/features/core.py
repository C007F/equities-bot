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
    """True range, averaged.

    Built with numpy maxima rather than pd.concat().max(axis=1): the concat
    version allocated a three-column frame per call and was 70% of total
    backtest time.
    """
    prev_close = df["close"].shift(1)
    hl = (df["high"] - df["low"]).to_numpy()
    hc = (df["high"] - prev_close).abs().to_numpy()
    lc = (df["low"] - prev_close).abs().to_numpy()
    # fmax, not maximum: pandas max(axis=1) skips NaN, and the first bar has a
    # NaN prev_close. np.maximum would propagate it and shift every early value.
    tr = np.fmax(hl, np.fmax(hc, lc))
    return pd.Series(tr, index=df.index).rolling(window, min_periods=2).mean()


def stop_atr(df: pd.DataFrame, minutes: int = 5, window: int = 14) -> float:
    """ATR measured on `minutes`-bar candles, for sizing stops.

    A stop must be wider than the noise it sits in. ATR on 1-minute bars
    measures 1-minute ranges - on QQQ that is ~1 bp, which is less than half
    the 3 bp round-trip cost, so a 1.2x stop is inside the spread and every
    trade is structurally a loser. Resampling first gives an excursion over a
    realistic holding period instead.
    """
    if len(df) < minutes * 3:
        return float(atr(df).iloc[-1]) * minutes ** 0.5
    agg = df.resample(f"{minutes}min").agg(
        {"high": "max", "low": "min", "close": "last"}).dropna()
    if len(agg) < 3:
        return float(atr(df).iloc[-1]) * minutes ** 0.5
    v = float(atr(agg, window).iloc[-1])
    return v if v == v and v > 0 else float(atr(df).iloc[-1]) * minutes ** 0.5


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


def efficiency_ratio(df: pd.DataFrame, window: int | None = None) -> float:
    """Kaufman efficiency ratio: net move divided by the path walked.

    1.0 is a straight line, 0.0 is pure noise. Chosen over ADX for the regime
    call because ADX on 30 one-minute bars saturates - it read 30-60 on almost
    every session, so the trend test passed nearly always and the
    mean-reversion strategy classified into existence roughly once a month.
    ER is scale-free and behaves the same on any bar size.
    """
    c = df["close"] if window is None else df["close"].tail(window)
    if len(c) < 3:
        return 0.0
    net = abs(float(c.iloc[-1]) - float(c.iloc[0]))
    path = float(c.diff().abs().sum())
    return net / path if path > 0 else 0.0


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
