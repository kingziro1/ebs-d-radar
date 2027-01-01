"""Unit tests for the verified No-Exhaustion order-flow guard on CR_MOM_DONCHIAN_1D."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ebs_radar.strategies.hypotheses import CryptoDonchianBreakout1D


def _make_breakout_df(taker_buy_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = 220
    idx = pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC")
    close = np.linspace(100.0, 150.0, n)
    # Force a clean breakout on the last closed bar
    close[-1] = 165.0
    high = close * 1.02
    low = close * 0.98
    vol = np.full(n, 1_000_000.0)
    vol[-1] = 2_000_000.0
    dv = vol * close
    tb_arr = np.full(n, 0.52)
    tb_arr[-1] = taker_buy_ratio

    df = pd.DataFrame(
        {
            "close_time": idx + pd.Timedelta(hours=23, minutes=59),
            "open": close * 0.99,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "dollar_volume": dv,
            "taker_buy_quote_vol": dv * tb_arr,
            "taker_buy_ratio": tb_arr,
            "dividend": np.zeros(n),
            "split_ratio": np.ones(n),
        },
        index=idx,
    )
    return df, df.copy()


def test_donchian_no_exhaustion_orderflow_guard() -> None:
    strat = CryptoDonchianBreakout1D()
    params = {"breakout_len": 20, "atr_stop": 2.5}

    # Clean breakout (taker_buy_ratio = 0.51 >= 0.48) passes
    df_ok, bench_ok = _make_breakout_df(0.51)
    sig_ok = strat.generate_signals(df_ok, bench_ok, params, min_dollar_vol=1e6, min_history_bars=180)
    assert bool(sig_ok["entry_signal"].iloc[-1]) is True
    assert bool(sig_ok["exhaustion_blocked"].iloc[-1]) is False

    # Toxic distribution breakout (taker_buy_ratio = 0.43 < 0.48) is blocked
    df_exh, bench_exh = _make_breakout_df(0.43)
    sig_exh = strat.generate_signals(df_exh, bench_exh, params, min_dollar_vol=1e6, min_history_bars=180)
    assert bool(sig_exh["entry_signal"].iloc[-1]) is False
    assert bool(sig_exh["exhaustion_blocked"].iloc[-1]) is True
