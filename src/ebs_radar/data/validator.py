"""Data quality validator auditing gaps, duplicates, OHLC sanity, liquidity, outliers, and timestamps."""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd


def validate_series(
    df: pd.DataFrame,
    symbol: str,
    market: str,
    timeframe: str,
    min_median_dollar_vol: float,
    benchmark_index: pd.DatetimeIndex | None = None,
    stale_hours: float = 48.0,
) -> dict[str, Any]:
    """Run deterministic data quality checks on an OHLCV DataFrame.

    Returns a structured audit record and a list of clean/sanitized issue flags.
    """
    issues: list[str] = []
    if df is None or df.empty:
        return {
            "symbol": symbol,
            "market": market,
            "timeframe": timeframe,
            "status": "FAILED",
            "bars": 0,
            "issues": ["بيانات فارغة أو تعذر الجلب"],
        }

    n = len(df)
    dup_count = int(df.index.duplicated().sum())
    monotonic = bool(df.index.is_monotonic_increasing)

    # OHLC sanity checks
    non_positive = int(((df[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum())
    bad_high = int((df["high"] < df[["open", "close", "low"]].max(axis=1) - 1e-9).sum())
    bad_low = int((df["low"] > df[["open", "close", "high"]].min(axis=1) + 1e-9).sum())
    neg_vol = int((df["volume"] < 0).sum())
    zero_vol = int((df["volume"] == 0).sum())

    # Gaps check
    diffs = df.index.to_series().diff().dropna()
    gap_count = 0
    missing_vs_benchmark = 0
    tf = timeframe.lower()
    if market == "crypto_spot":
        if tf == "1d":
            gap_count = int((diffs > pd.Timedelta(hours=26)).sum())
        elif tf == "4h":
            gap_count = int((diffs > pd.Timedelta(hours=5)).sum())
        elif tf == "1h":
            gap_count = int((diffs > pd.Timedelta(hours=2)).sum())
        elif tf == "15m":
            gap_count = int((diffs > pd.Timedelta(minutes=35)).sum())
    elif market == "us_equities":
        # Long holidays can span 4-5 calendar days; overnight gaps are normal for intraday US equities
        gap_count = int((diffs > pd.Timedelta(days=5)).sum())
        if tf == "1d" and benchmark_index is not None and len(benchmark_index) > 0:
            aligned_bench = benchmark_index[(benchmark_index >= df.index[0]) & (benchmark_index <= df.index[-1])]
            missing_vs_benchmark = int(len(aligned_bench.difference(df.index)))

    # Extreme return outliers (potential bad ticks or unadjusted corporate actions)
    ret = df["close"].pct_change().dropna()
    jump_thresh = 1.20 if market == "crypto_spot" else 0.55
    extreme_jumps = int((ret.abs() > jump_thresh).sum())

    # Liquidity audit (scale daily threshold down to per-bar threshold for intraday)
    bars_per_day = {"1d": 1.0, "4h": 6.0 if market == "crypto_spot" else 2.0, "1h": 24.0 if market == "crypto_spot" else 6.5, "15m": 96.0 if market == "crypto_spot" else 26.0}.get(tf, 1.0)
    bar_min_dv = min_median_dollar_vol / bars_per_day
    dv = df["dollar_volume"]
    med_dv_all = float(dv.median()) if len(dv) else 0.0
    med_dv_20 = float(dv.tail(20).median()) if len(dv) >= 20 else med_dv_all
    eligible_liq_pct = float((dv.rolling(20, min_periods=5).median() >= bar_min_dv).mean())

    # Freshness audit
    now_utc = dt.datetime.now(dt.timezone.utc)
    last_close = df["close_time"].iloc[-1] if "close_time" in df.columns else df.index[-1]
    if last_close.tzinfo is None:
        last_close = last_close.tz_localize("UTC")
    age_hours = float((now_utc - last_close.to_pydatetime()).total_seconds() / 3600.0)
    is_stale = age_hours > stale_hours

    if dup_count > 0:
        issues.append(f"تكرار في التوقيت ({dup_count})")
    if not monotonic:
        issues.append("الترتيب الزمني غير تصاعدي")
    if non_positive > 0:
        issues.append(f"أسعار غير موجبة ({non_positive})")
    if bad_high > 0 or bad_low > 0:
        issues.append(f"خلل اتساق OHLC (high={bad_high}, low={bad_low})")
    if neg_vol > 0:
        issues.append(f"حجم تداول سالب ({neg_vol})")
    if gap_count > 0:
        issues.append(f"فجوات زمنية ({gap_count})")
    if missing_vs_benchmark > 3:
        issues.append(f"أيام تداول ناقصة مقابل المؤشر ({missing_vs_benchmark})")
    if extreme_jumps > 0:
        issues.append(f"قفزات سعرية حادة في شمعة واحدة ({extreme_jumps})")
    if med_dv_20 < bar_min_dv:
        issues.append(f"السيولة الحالية أقل من الحد (${med_dv_20:,.0f})")
    if is_stale:
        issues.append(f"بيانات قديمة ({age_hours:.1f} ساعة)")

    # Severity classification
    if non_positive > 0 or not monotonic or n < 100:
        status = "FAILED"
    elif bad_high > 0 or bad_low > 0 or gap_count > 10 or is_stale:
        status = "WARNING"
    else:
        status = "OK"

    return {
        "symbol": symbol,
        "market": market,
        "timeframe": tf,
        "status": status,
        "bars": n,
        "start_utc": df.index[0].isoformat(),
        "end_utc": df.index[-1].isoformat(),
        "last_close_time_utc": last_close.isoformat(),
        "age_hours": round(age_hours, 2),
        "is_stale": is_stale,
        "duplicates": dup_count,
        "gaps": gap_count,
        "missing_vs_benchmark": missing_vs_benchmark,
        "ohlc_errors": bad_high + bad_low + non_positive,
        "zero_volume_bars": zero_vol,
        "extreme_jumps": extreme_jumps,
        "median_dollar_vol_20d": round(med_dv_20 * bars_per_day, 2),
        "median_dollar_vol_all": round(med_dv_all * bars_per_day, 2),
        "eligible_liquidity_pct": round(eligible_liq_pct * 100.0, 2),
        "dividends_count": int((df["dividend"] > 0).sum()) if "dividend" in df.columns else 0,
        "splits_count": int((df["split_ratio"] != 1.0).sum()) if "split_ratio" in df.columns else 0,
        "issues": issues,
    }


def sanitize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean minor floating-point OHLC inconsistencies without altering real price history."""
    out = df.copy()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out[(out["open"] > 0) & (out["high"] > 0) & (out["low"] > 0) & (out["close"] > 0)]
    out["high"] = out[["open", "high", "low", "close"]].max(axis=1)
    out["low"] = out[["open", "high", "low", "close"]].min(axis=1)
    out["volume"] = out["volume"].clip(lower=0.0)
    out["dollar_volume"] = out["dollar_volume"].clip(lower=0.0)
    return out
