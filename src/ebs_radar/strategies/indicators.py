"""Strictly causal (zero-lookahead) technical and market-structure indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(100.0).where(~(avg_gain.isna() & avg_loss.isna()), np.nan)


def prior_rolling_max(series: pd.Series, window: int) -> pd.Series:
    """Highest value over the prior `window` bars strictly excluding the current bar (t-window .. t-1)."""
    return series.shift(1).rolling(window=window, min_periods=window).max()


def prior_rolling_min(series: pd.Series, window: int) -> pd.Series:
    """Lowest value over the prior `window` bars strictly excluding the current bar (t-window .. t-1)."""
    return series.shift(1).rolling(window=window, min_periods=window).min()


def bollinger_width_percentile(series: pd.Series, bb_len: int = 20, rank_len: int = 120) -> pd.Series:
    mid = sma(series, bb_len)
    std = series.rolling(bb_len, min_periods=bb_len).std(ddof=0)
    width = (4.0 * std) / mid.replace(0.0, np.nan)
    min_w = width.rolling(rank_len, min_periods=rank_len).min()
    max_w = width.rolling(rank_len, min_periods=rank_len).max()
    return (width - min_w) / (max_w - min_w).replace(0.0, np.nan)


def align_benchmark(asset_index: pd.DatetimeIndex, bench_df: pd.DataFrame) -> pd.DataFrame:
    """Causally align benchmark bars to asset index using backward-only fill (never future data)."""
    if bench_df is None or bench_df.empty:
        return pd.DataFrame(index=asset_index)
    return bench_df.reindex(asset_index, method="ffill")


def rolling_vwap(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Strictly causal rolling VWAP over the past `window` bars."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = (tp * df["volume"]).rolling(window=window, min_periods=window).sum()
    vv = df["volume"].rolling(window=window, min_periods=window).sum()
    return pv / vv.replace(0.0, np.nan)


def session_vwap(df: pd.DataFrame, tz_name: str = "America/New_York") -> pd.Series:
    """Strictly causal cumulative intraday VWAP resetting at the start of each calendar session."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    day_key = df.index.tz_convert(tz_name).strftime("%Y-%m-%d")
    cum_pv = pv.groupby(day_key).cumsum()
    cum_v = df["volume"].groupby(day_key).cumsum()
    return cum_pv / cum_v.replace(0.0, np.nan)

