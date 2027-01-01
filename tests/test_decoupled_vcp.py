"""Unit tests verifying zero-lookahead causality and Anti-Chase protection for CR_DECOUPLED_VCP_4H."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ebs_radar.strategies.decoupled_vcp import CryptoDecoupledVCP4H


def _make_synthetic_4h_data(n: int = 320, breakout_jump: float = 1.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    # Flat-to-slightly-down BTC benchmark
    btc_close = np.linspace(100.0, 95.0, n)
    btc = pd.DataFrame(
        {
            "open": btc_close,
            "high": btc_close * 1.01,
            "low": btc_close * 0.99,
            "close": btc_close,
            "volume": np.full(n, 1000.0),
            "dollar_volume": np.full(n, 50_000_000.0),
        },
        index=idx,
    )

    # Asset: slow uptrend -> ignition wave around bar 275 -> tight coil 290..310 -> breakout at bar 311
    close = np.linspace(1.0, 1.4, n)
    vol = np.full(n, 1_000_000.0)
    # Ignition impulse around bar 275 (+45% surge with 6x volume)
    close[270:290] = np.linspace(1.35, 1.95, 20)
    vol[275] = 7_500_000.0
    # Tight coil with volume dry-up from bar 290..310
    close[290:311] = 1.95 + np.sin(np.linspace(0, 4, 21)) * 0.03
    vol[290:311] = 350_000.0
    # Breakout bar at index 311
    coil_high_est = np.max(close[299:311] * 1.01)
    close[311] = coil_high_est * breakout_jump
    vol[311] = 5_000_000.0
    close[312:] = close[311] * 1.02

    high = close * 1.01
    low = close * 0.99
    # Make ignition bar taller so ATR contracts during coil
    high[274:278] = close[274:278] * 1.12
    low[274:278] = close[274:278] * 0.88
    # Realistic breakout bar range
    high[311] = close[311] * 1.01
    low[311] = min(close[310], close[311] * 0.99)

    df = pd.DataFrame(
        {
            "open": np.r_[close[0], close[:-1]],
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "dollar_volume": vol * close,
            "taker_buy_ratio": np.full(n, 0.58),
            "dividend": np.zeros(n),
            "split_ratio": np.ones(n),
        },
        index=idx,
    )
    return df, btc


def test_decoupled_vcp_strict_causality_no_lookahead() -> None:
    df, btc = _make_synthetic_4h_data(n=320, breakout_jump=1.05)
    strat = CryptoDecoupledVCP4H()
    params = {"coil_len": 12, "vol_mult": 2.0, "target_r": 2.5}

    sig_full = strat.generate_signals(df, btc, params, min_dollar_vol=100_000.0, min_history_bars=240)

    # Corrupt all bars strictly AFTER bar 311 and verify bar <= 311 signals are bit-for-bit identical
    df_mut = df.copy()
    btc_mut = btc.copy()
    df_mut.iloc[312:, df_mut.columns.get_loc("close")] *= 0.25
    df_mut.iloc[312:, df_mut.columns.get_loc("high")] *= 5.0
    df_mut.iloc[312:, df_mut.columns.get_loc("volume")] *= 50.0
    btc_mut.iloc[312:, btc_mut.columns.get_loc("close")] *= 3.0

    sig_mut = strat.generate_signals(df_mut, btc_mut, params, min_dollar_vol=100_000.0, min_history_bars=240)

    for col in ("eligible", "entry_signal", "exit_signal", "stop_price", "target_price"):
        pd.testing.assert_series_equal(sig_full[col].iloc[:312], sig_mut[col].iloc[:312], check_exact=False)


def test_decoupled_vcp_anti_chase_blocks_extended_climax() -> None:
    strat = CryptoDecoupledVCP4H()
    params = {"coil_len": 12, "vol_mult": 2.0, "target_r": 2.5}

    df_clean, btc = _make_synthetic_4h_data(n=320, breakout_jump=1.05)
    sig_clean = strat.generate_signals(df_clean, btc, params, min_dollar_vol=100_000.0, min_history_bars=240)
    assert bool(sig_clean["entry_signal"].iloc[311]) is True
    assert bool(sig_clean["anti_chase_blocked"].iloc[311]) is False

    df_chased, btc2 = _make_synthetic_4h_data(n=320, breakout_jump=1.22)
    sig_chased = strat.generate_signals(df_chased, btc2, params, min_dollar_vol=100_000.0, min_history_bars=240)
    assert bool(sig_chased["entry_signal"].iloc[311]) is False
    assert bool(sig_chased["anti_chase_blocked"].iloc[311]) is True
