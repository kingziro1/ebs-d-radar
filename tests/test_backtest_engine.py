"""Unit tests guaranteeing zero lookahead, conservative intra-bar stop-first, gap-through stops, costs, and dividends."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ebs_radar.backtest.engine import simulate_symbol_trades


def _make_df(rows):
    idx = pd.date_range("2025-01-01", periods=len(rows), freq="D", tz="UTC")
    df = pd.DataFrame(rows, index=idx)
    df["volume"] = 1_000_000.0
    df["dollar_volume"] = df["close"] * df["volume"]
    if "dividend" not in df.columns:
        df["dividend"] = 0.0
    df["close_time"] = idx + pd.Timedelta(hours=23)
    return df


def _make_sig(df, entry_idx, stop_px, target_px=np.nan):
    sig = pd.DataFrame(
        {
            "eligible": True,
            "entry_signal": False,
            "exit_signal": False,
            "stop_price": stop_px,
            "target_price": target_px,
            "trail_atr_mult": np.nan,
            "trail_activation_r": 0.0,
            "max_hold": 20,
            "atr": 2.0,
        },
        index=df.index,
    )
    sig.iloc[entry_idx, sig.columns.get_loc("entry_signal")] = True
    return sig


def test_zero_lookahead_fills_at_next_bar_open():
    df = _make_df(
        [
            {"open": 100, "high": 101, "low": 99, "close": 100},
            {"open": 100, "high": 102, "low": 99, "close": 101},   # signal at bar 1 close
            {"open": 103, "high": 105, "low": 102, "close": 104},  # fill at bar 2 open = 103
            {"open": 104, "high": 115, "low": 103, "close": 114},  # hits target
            {"open": 114, "high": 115, "low": 113, "close": 114},
        ]
    )
    sig = _make_sig(df, entry_idx=1, stop_px=97.0, target_px=109.0)
    trades, _ = simulate_symbol_trades("TST", "us_equities", "1d", "S1", df, sig, side_cost_bps=10.0)
    assert len(trades) == 1
    t = trades[0]
    assert t.signal_time == df.index[1]
    assert t.entry_time == df.index[2]
    assert abs(t.entry_price - 103.0 * 1.001) < 1e-6
    assert t.costs_usd > 0


def test_conservative_intrabar_stop_target_conflict_hits_stop_first():
    df = _make_df(
        [
            {"open": 100, "high": 101, "low": 99, "close": 100},
            {"open": 100, "high": 101, "low": 99, "close": 100},   # signal at bar 1
            {"open": 100, "high": 102, "low": 99, "close": 101},   # entry at bar 2 open=100, stop=96, target=108
            {"open": 101, "high": 112, "low": 92, "close": 110},   # BOTH stop (96) and target (108) touched!
            {"open": 110, "high": 111, "low": 109, "close": 110},
        ]
    )
    sig = _make_sig(df, entry_idx=1, stop_px=96.0, target_px=108.0)
    trades, _ = simulate_symbol_trades("TST", "us_equities", "1d", "S1", df, sig, side_cost_bps=10.0)
    assert len(trades) == 1
    t = trades[0]
    assert t.intrabar_conflict is True
    assert t.exit_reason == "stop_conservative_conflict"
    assert t.net_pnl_usd < 0


def test_gap_through_stop_fills_at_worse_open_and_credits_dividends():
    df = _make_df(
        [
            {"open": 100, "high": 101, "low": 99, "close": 100, "dividend": 0.0},
            {"open": 100, "high": 101, "low": 99, "close": 100, "dividend": 0.0},   # signal
            {"open": 100, "high": 102, "low": 99, "close": 101, "dividend": 0.0},   # entry open=100, stop=96
            {"open": 101, "high": 102, "low": 99, "close": 100, "dividend": 2.0},   # ex-div $2/sh while holding
            {"open": 90, "high": 92, "low": 89, "close": 91, "dividend": 0.0},      # gap down to 90 < 96 stop!
        ]
    )
    sig = _make_sig(df, entry_idx=1, stop_px=96.0, target_px=112.0)
    trades, _ = simulate_symbol_trades("TST", "us_equities", "1d", "S1", df, sig, side_cost_bps=0.0)
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "stop_gap"
    assert abs(t.exit_price - 90.0) < 1e-6
    assert t.dividends_usd > 0
    # Gross loss = -10/sh, dividend = +2/sh -> net = -8/sh
    assert abs((t.net_pnl_usd / t.shares) - (-8.0)) < 1e-6


def test_deflated_sharpe_penalizes_coin_flips_and_passes_real_edge():
    from ebs_radar.backtest.metrics import deflated_sharpe_diagnostics

    rng = np.random.default_rng(42)
    # Reproduce video benchmark: 26 years daily (6500 obs), 1000 random tries -> Luck Bar ~ 0.61 annualized
    coin = rng.normal(loc=0.0, scale=0.01, size=6500)
    diag_coin = deflated_sharpe_diagnostics(coin, n_trials=1000, trades_per_year=250)
    assert diag_coin["passes_dsr_95"] is False
    assert 0.58 <= diag_coin["luck_bar_annualized"] <= 0.64

    # Strong persistent edge across large sample clears DSR >= 0.95
    strong = rng.normal(loc=0.0025, scale=0.01, size=600)
    diag_strong = deflated_sharpe_diagnostics(strong, n_trials=172, trades_per_year=80)
    assert diag_strong["dsr_prob"] >= 0.95
    assert diag_strong["passes_dsr_95"] is True

