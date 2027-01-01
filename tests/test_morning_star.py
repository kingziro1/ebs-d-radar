"""Unit tests verifying causality and pending Buy-Stop behavior of Hypothesis #17 (Morning Star)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ebs_radar.strategies.morning_star import (
    detect_morning_evening_stars,
    simulate_morning_star_trades,
)


def _make_morning_star_df(next_bar_breaks_high: bool = True) -> pd.DataFrame:
    n = 240
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    # Uptrend above MA14 & MA200
    close = np.linspace(100.0, 130.0, n)
    open_ = close - 0.1
    high = close + 0.4
    low = close - 0.4

    # Construct clean Morning Star at bars 220 (C1), 221 (C2), 222 (C3)
    # Bar 220: strong red candle
    open_[220] = 128.0; close[220] = 125.0; high[220] = 128.2; low[220] = 124.8
    # Bar 221: small star/doji
    open_[221] = 125.0; close[221] = 125.1; high[221] = 125.6; low[221] = 124.5
    # Bar 222: strong green candle closing above C1 midpoint (126.5) and above MA14/MA200
    open_[222] = 125.2; close[222] = 128.8; high[222] = 129.0; low[222] = 125.0

    # Bar 223: either breaks above High[222] (129.0) or stays below
    if next_bar_breaks_high:
        open_[223] = 128.8; high[223] = 130.0; low[223] = 128.5; close[223] = 129.8
        # Bar 224+: hits 2R target (risk = 129.0 - 124.5 = 4.5 -> target = 138.0)
        open_[224] = 129.8; high[224] = 139.0; low[224] = 129.5; close[224] = 138.5
    else:
        open_[223] = 128.6; high[223] = 128.9; low[223] = 127.0; close[223] = 127.5
        open_[224] = 127.5; high[224] = 128.0; low[224] = 124.0; close[224] = 124.2

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": np.full(n, 1000.0), "dollar_volume": np.full(n, 1e6)},
        index=idx,
    )


def test_morning_star_strict_causality_and_buy_stop_filter() -> None:
    df_hit = _make_morning_star_df(next_bar_breaks_high=True)
    setups = detect_morning_evening_stars(df_hit, ma_type="SMA", star_max_ratio=0.50)
    assert bool(setups["long_setup"].iloc[222]) is True

    # Mutate future bars strictly after 222 -> setup at <=222 must remain identical
    df_mut = df_hit.copy()
    df_mut.iloc[223:, df_mut.columns.get_loc("close")] *= 0.5
    df_mut.iloc[223:, df_mut.columns.get_loc("high")] *= 0.5
    df_mut.iloc[223:, df_mut.columns.get_loc("low")] *= 0.5
    setups_mut = detect_morning_evening_stars(df_mut, ma_type="SMA", star_max_ratio=0.50)
    pd.testing.assert_series_equal(setups["long_setup"].iloc[:223], setups_mut["long_setup"].iloc[:223])

    # Buy Stop fills at High[222]=129.0 and hits 2R target on bar 224
    trades_hit = simulate_morning_star_trades(
        "GOLD", "gold", "1h", "TEST", df_hit, setups, side_cost_bps=0.0, order_expiry=1, target_r=2.0
    )
    assert len(trades_hit) == 1
    assert abs(trades_hit[0].entry_price - 129.0) < 1e-6
    assert abs(trades_hit[0].r_multiple - 2.0) < 1e-6
    assert trades_hit[0].exit_reason == "target"

    # When bar 223 fails to break High[222], Buy Stop expires with 0 trades taken!
    df_miss = _make_morning_star_df(next_bar_breaks_high=False)
    setups_miss = detect_morning_evening_stars(df_miss, ma_type="SMA", star_max_ratio=0.50)
    trades_miss = simulate_morning_star_trades(
        "GOLD", "gold", "1h", "TEST", df_miss, setups_miss, side_cost_bps=0.0, order_expiry=1, target_r=2.0
    )
    assert len(trades_miss) == 0
