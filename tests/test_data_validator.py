"""Unit tests for data quality validation, closed-candle sanitization, and split/dividend checks."""

from __future__ import annotations

import datetime as dt

import pandas as pd

from ebs_radar.data.validator import sanitize_ohlcv, validate_series


def test_validator_catches_ohlc_and_gaps():
    idx = pd.to_datetime(
        ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"], utc=True
    )
    df = pd.DataFrame(
        {
            "open": [100.0, 102.0, 103.0, 104.0],
            "high": [99.0, 105.0, 106.0, 107.0],  # bad high < open on row 0
            "low": [98.0, 101.0, 102.0, 103.0],
            "close": [101.0, 104.0, 105.0, 106.0],
            "volume": [1000.0, 1000.0, 1000.0, 1000.0],
            "dollar_volume": [2e7, 2e7, 2e7, 2e7],
            "dividend": [0.0, 0.0, 0.0, 0.0],
            "split_ratio": [1.0, 1.0, 1.0, 1.0],
            "close_time": idx + pd.Timedelta(hours=23),
        },
        index=idx,
    )
    audit = validate_series(df, "TESTUSDT", "crypto_spot", "1d", min_median_dollar_vol=1e7)
    assert audit["ohlc_errors"] >= 1
    assert audit["gaps"] >= 1
    clean = sanitize_ohlcv(df)
    assert (clean["high"] >= clean[["open", "close"]].max(axis=1)).all()
    assert (clean["low"] <= clean[["open", "close"]].min(axis=1)).all()


def test_us_equities_1h_to_4h_session_resampling():
    from ebs_radar.data.fetchers import resample_us_equities_1h_to_4h

    # One full regular US session (09:30..15:30 ET -> 7 hourly bars = 14:30..20:30 UTC in EST)
    idx = pd.to_datetime(
        [
            "2026-12-18 14:30:00",
            "2026-12-18 15:30:00",
            "2026-12-18 16:30:00",
            "2026-12-18 17:30:00",
            "2026-12-18 18:30:00",
            "2026-12-18 19:30:00",
            "2026-12-18 20:30:00",
        ],
        utc=True,
    )
    df_1h = pd.DataFrame(
        {
            "open": [100, 101, 102, 103, 104, 105, 106],
            "high": [102, 103, 104, 105, 106, 107, 108],
            "low": [99, 100, 101, 102, 103, 104, 105],
            "close": [101, 102, 103, 104, 105, 106, 107],
            "volume": [100.0] * 7,
            "dollar_volume": [10000.0] * 7,
            "dividend": [0.0] * 7,
            "close_time": idx + pd.Timedelta(hours=1),
        },
        index=idx,
    )
    df_4h, meta = resample_us_equities_1h_to_4h(df_1h, "SPY")
    assert len(df_4h) == 2
    assert df_4h["open"].iloc[0] == 100.0
    assert df_4h["close"].iloc[0] == 104.0
    assert df_4h["volume"].iloc[0] == 400.0
    assert df_4h["open"].iloc[1] == 104.0
    assert df_4h["close"].iloc[1] == 107.0
    assert df_4h["volume"].iloc[1] == 300.0

