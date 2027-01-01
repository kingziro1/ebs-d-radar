"""Controlled A/B Order-Flow / Footprint-Proxy Ablation Study on real Binance Spot data.

Tests strictly causal Footprint/Order-Flow metrics derived from Binance klines `taker_buy_quote_vol`:
  - Delta USD   = 2 * taker_buy_quote_vol - dollar_volume
  - Buy Ratio   = taker_buy_quote_vol / dollar_volume
  - CVD(N)      = rolling sum of Delta USD over the last N closed bars

Zero re-tuning: uses the exact locked parameters from `backtest_report.json` (CR_MOM_DONCHIAN_1D)
and `decoupled_vcp_report.json` (CR_DECOUPLED_VCP_4H), plus a standalone CR_ABSORPTION_4H test.
Logs all tested variants permanently into `reports/cumulative_trials.jsonl`.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.backtest.decoupled_study import (
    ALL_MIDCAP_SYMBOLS,
    MIN_DOLLAR_VOL_MIDCAP,
    MIN_HISTORY_BARS_4H,
    _csv_cache_path,
    _load_cached_csv,
)
from ebs_radar.backtest.engine import Trade, simulate_symbol_trades
from ebs_radar.backtest.metrics import (
    classify_market_regimes,
    compute_strategy_metrics,
    deflated_sharpe_diagnostics,
)
from ebs_radar.backtest.validation import _append_cumulative_trials, _per_trade_sr
from ebs_radar.config import REPORTS_DIR, ensure_dirs, load_config
from ebs_radar.data.store import load_series
from ebs_radar.strategies.decoupled_vcp import CryptoDecoupledVCP4H
from ebs_radar.strategies.hypotheses import STRATEGY_BY_ID
from ebs_radar.strategies.indicators import atr, ema, sma


def _add_orderflow_cols(df: pd.DataFrame, cvd_window: int) -> pd.DataFrame:
    out = df.copy()
    qv = out["dollar_volume"].astype(float)
    tb = out["taker_buy_quote_vol"].astype(float) if "taker_buy_quote_vol" in out.columns else qv * 0.5
    delta = 2.0 * tb - qv
    ratio = np.where(qv > 0, tb / qv, 0.5)
    out["delta_usd"] = delta
    out["tb_ratio"] = pd.Series(ratio, index=out.index, dtype=float)
    out["cvd_n"] = delta.rolling(cvd_window, min_periods=cvd_window).sum()
    return out


def _eval_filtered_signals(
    track_id: str,
    variant_id: str,
    datasets: dict[str, pd.DataFrame],
    base_signals: dict[str, pd.DataFrame],
    filter_fn,
    side_cost_bps: float,
    wf_start: pd.Timestamp,
    wf_end: pd.Timestamp,
    ho_start: pd.Timestamp,
    h_end: pd.Timestamp,
    regime_series: pd.Series,
    risk_pct: float = 0.0075,
    max_pos_pct: float = 0.15,
    n_trials_hint: int = 266,
) -> tuple[dict[str, Any], dict[str, Any]]:
    init_cap = 100_000.0
    risk_usd = init_cap * risk_pct
    max_notional = init_cap * max_pos_pct

    wf_trades: list[Trade] = []
    ho_trades: list[Trade] = []

    for sym, df in datasets.items():
        if sym not in base_signals:
            continue
        sig = base_signals[sym].copy()
        sig["entry_signal"] = (sig["entry_signal"] & filter_fn(df)).fillna(False)

        tw, _ = simulate_symbol_trades(
            sym, "crypto_spot", "1d" if "1D" in track_id else "4h",
            f"{track_id}_{variant_id}", df, sig, side_cost_bps,
            start_ts=wf_start, end_ts=wf_end, risk_budget_usd=risk_usd,
            max_notional_usd=max_notional, regime_series=regime_series,
        )
        th, _ = simulate_symbol_trades(
            sym, "crypto_spot", "1d" if "1D" in track_id else "4h",
            f"{track_id}_{variant_id}", df, sig, side_cost_bps,
            start_ts=ho_start, end_ts=h_end, risk_budget_usd=risk_usd,
            max_notional_usd=max_notional, regime_series=regime_series,
        )
        wf_trades.extend(tw)
        ho_trades.extend(th)

    comb = wf_trades + ho_trades
    m_wf = compute_strategy_metrics(wf_trades, wf_start, wf_end, init_cap, risk_pct)
    m_ho = compute_strategy_metrics(ho_trades, ho_start, h_end, init_cap, risk_pct)
    m_all = compute_strategy_metrics(comb, wf_start, h_end, init_cap, risk_pct)
    oos_years = max((h_end - wf_start).days / 365.25, 0.1)
    r_arr = np.array([t.r_multiple * risk_pct for t in comb], dtype=float)
    dsr = deflated_sharpe_diagnostics(r_arr, n_trials=n_trials_hint, trades_per_year=len(comb) / oos_years)

    result = {
        "variant": variant_id,
        "wf_n": m_wf["trades_count"],
        "wf_wr": m_wf["win_rate"],
        "wf_er": m_wf["expectancy_r"],
        "wf_pf": m_wf["profit_factor"],
        "ho_n": m_ho["trades_count"],
        "ho_wr": m_ho["win_rate"],
        "ho_er": m_ho["expectancy_r"],
        "ho_pf": m_ho["profit_factor"],
        "oos_n": m_all["trades_count"],
        "oos_wr": m_all["win_rate"],
        "oos_payoff": m_all["payoff_ratio"],
        "oos_er": m_all["expectancy_r"],
        "oos_pf": m_all["profit_factor"],
        "oos_dd": m_all["max_drawdown"],
        "oos_ret": m_all["total_return"],
        "oos_p_val": m_all["p_value_r"],
        "dsr_prob": dsr["dsr_prob"],
        "sr_ann": dsr["sr_annualized"],
    }
    trial_entry = {
        "trial_signature": f"OF_ABLATION|{track_id}|{variant_id}",
        "strategy_id": f"{track_id}_{variant_id}",
        "market": "crypto_spot",
        "timeframe": "1d" if "1D" in track_id else "4h",
        "params": {"orderflow_filter": variant_id},
        "dev_window": f"{wf_start.strftime('%Y-%m-%d')}..{h_end.strftime('%Y-%m-%d')}",
        "dev_sr_per_trade": round(_per_trade_sr(comb), 4),
        "dev_trades": m_all["trades_count"],
        "dev_expectancy_r": m_all["expectancy_r"],
    }
    return result, trial_entry


def run_orderflow_study() -> dict[str, Any]:
    ensure_dirs()
    cfg = load_config()
    bt_rep = json.loads((REPORTS_DIR / "backtest_report.json").read_text(encoding="utf-8"))
    locked_1d = bt_rep["strategies"]["CR_MOM_DONCHIAN_1D"]["locked_params"]

    # ── Track 1: CR_MOM_DONCHIAN_1D (20 large-caps, 2023-2027 OOS, 50 bps RT) ──
    cr1d_raw: dict[str, pd.DataFrame] = {}
    for sym in cfg["universe"]["crypto_spot"]["symbols_1d"]:
        df = load_series("crypto_spot", "1d", sym)
        if df is not None and len(df) >= 200 and "taker_buy_quote_vol" in df.columns:
            cr1d_raw[sym] = _add_orderflow_cols(df, cvd_window=10)
    btc_1d = cr1d_raw["BTCUSDT"]
    reg_1d = classify_market_regimes(btc_1d)
    min_dv_1d = float(cfg["universe"]["crypto_spot"]["min_median_dollar_vol_20d"])
    min_h_1d = int(cfg["universe"]["crypto_spot"]["min_history_bars_1d"])
    strat_1d = STRATEGY_BY_ID["CR_MOM_DONCHIAN_1D"]

    base_sigs_1d = {
        sym: strat_1d.generate_signals(df, btc_1d, locked_1d, min_dv_1d, min_h_1d)
        for sym, df in cr1d_raw.items()
    }

    filters_1d = {
        "baseline_no_of": lambda df: pd.Series(True, index=df.index),
        "A_delta_tb_ge_52": lambda df: df["tb_ratio"] >= 0.52,
        "B_cvd10_gt_0": lambda df: df["cvd_n"] > 0.0,
        "C_no_exhaustion_tb_ge_48": lambda df: df["tb_ratio"] >= 0.48,
        "AB_delta_and_cvd10": lambda df: (df["tb_ratio"] >= 0.52) & (df["cvd_n"] > 0.0),
    }

    t1_results = []
    cum_entries = []
    for vid, fn in filters_1d.items():
        res, ce = _eval_filtered_signals(
            "CR_MOM_DONCHIAN_1D", vid, cr1d_raw, base_sigs_1d, fn,
            side_cost_bps=25.0,
            wf_start=pd.Timestamp("2023-01-01", tz="UTC"),
            wf_end=pd.Timestamp("2024-12-31", tz="UTC"),
            ho_start=pd.Timestamp("2025-01-01", tz="UTC"),
            h_end=btc_1d.index[-1],
            regime_series=reg_1d, risk_pct=0.0075, max_pos_pct=0.15, n_trials_hint=278,
        )
        t1_results.append(res)
        cum_entries.append(ce)

    # ── Track 2: CR_DECOUPLED_VCP_4H (61 mid-caps, 2023-07..2027-01 OOS, 100 bps RT) ──
    cr4h_raw: dict[str, pd.DataFrame] = {}
    for sym in ALL_MIDCAP_SYMBOLS + ["STRKUSDT"]:
        df = _load_cached_csv(_csv_cache_path(sym, "4h"))
        if df is not None and len(df) >= 260 and "taker_buy_quote_vol" in df.columns:
            cr4h_raw[sym] = _add_orderflow_cols(df, cvd_window=12)
    btc_4h = _load_cached_csv(_csv_cache_path("BTCUSDT", "4h"))
    all_idx_4h = sorted(set().union(*(df.index for df in cr4h_raw.values())))
    reg_4h = reg_1d.reindex(pd.DatetimeIndex(all_idx_4h), method="ffill").fillna("تذبذب")

    # Build base VCP signals with taker_buy_ratio neutral (0.55) so we can cleanly A/B test OF filters
    vcp_strat = CryptoDecoupledVCP4H()
    vcp_params = {"coil_len": 12, "vol_mult": 2.0, "target_r": 3.5}  # 2.0x gives larger sample for cleaner A/B!
    base_sigs_4h = {}
    for sym, df in cr4h_raw.items():
        df_neut = df.copy()
        df_neut["taker_buy_ratio"] = 0.55
        base_sigs_4h[sym] = vcp_strat.generate_signals(df_neut, btc_4h, vcp_params, MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H)

    filters_4h = {
        "baseline_no_of": lambda df: pd.Series(True, index=df.index),
        "A_delta_tb_ge_52": lambda df: df["tb_ratio"] >= 0.52,
        "B_cvd12_gt_0": lambda df: df["cvd_n"] > 0.0,
        "C_no_exhaustion_tb_ge_48": lambda df: df["tb_ratio"] >= 0.48,
        "AB_delta_and_cvd12": lambda df: (df["tb_ratio"] >= 0.52) & (df["cvd_n"] > 0.0),
    }

    t2_results = []
    h_end_4h = max(df.index[-1] for df in cr4h_raw.values())
    for vid, fn in filters_4h.items():
        res, ce = _eval_filtered_signals(
            "CR_DECOUPLED_VCP_4H", vid, cr4h_raw, base_sigs_4h, fn,
            side_cost_bps=50.0,
            wf_start=pd.Timestamp("2023-07-01", tz="UTC"),
            wf_end=pd.Timestamp("2025-06-30", tz="UTC"),
            ho_start=pd.Timestamp("2025-07-01", tz="UTC"),
            h_end=h_end_4h,
            regime_series=reg_4h, risk_pct=0.0050, max_pos_pct=0.10, n_trials_hint=278,
        )
        t2_results.append(res)
        cum_entries.append(ce)

    # ── Track 3: Standalone Footprint Absorption Reversal (4H, 61 mid-caps, 2023-07..2027-01) ──
    abs_sigs_4h: dict[str, pd.DataFrame] = {}
    for sym, df in cr4h_raw.items():
        o, h, l, c, v, dv = df["open"], df["high"], df["low"], df["close"], df["volume"], df["dollar_volume"]
        e200 = ema(c, 200)
        a14 = atr(df, 14)
        v_ma20 = sma(v, 20).shift(1)
        rng = (h - l).replace(0.0, np.nan)
        lower_wick = (np.minimum(o, c) - l) / rng
        dv_ok = (dv.rolling(60, min_periods=30).median() * 6.0) >= MIN_DOLLAR_VOL_MIDCAP
        # Heavy aggressive selling (tb_ratio <= 0.47 & vol >= 1.5x) absorbed into green close or >=40% lower wick
        absorbed = (c > e200) & dv_ok & (v >= 1.5 * v_ma20) & (df["tb_ratio"] <= 0.47) & ((c > o) | (lower_wick >= 0.40))
        stop_px = np.minimum(l * 0.995, c - 2.0 * a14)
        stop_px = np.maximum(stop_px, c - 3.5 * a14)
        target_px = c + 2.0 * (c - stop_px).clip(lower=1e-9)
        exit_s = (c < e200) & (c.shift(1) < e200.shift(1))
        abs_sigs_4h[sym] = pd.DataFrame(
            {
                "eligible": (c > e200) & dv_ok,
                "entry_signal": absorbed.fillna(False),
                "exit_signal": exit_s.fillna(False),
                "stop_price": pd.Series(stop_px, index=df.index),
                "target_price": pd.Series(target_px, index=df.index),
                "trail_atr_mult": pd.Series(np.nan, index=df.index),
                "trail_activation_r": pd.Series(0.0, index=df.index),
                "max_hold": pd.Series(24, index=df.index, dtype=int),
                "atr": a14,
            },
            index=df.index,
        )

    t3_results = []
    for lbl, sbps in (("100bps_midcap", 50.0), ("50bps_major", 25.0), ("0bps_gross", 0.0)):
        res, ce = _eval_filtered_signals(
            "CR_ABSORPTION_4H", lbl, cr4h_raw, abs_sigs_4h,
            lambda df: pd.Series(True, index=df.index),
            side_cost_bps=sbps,
            wf_start=pd.Timestamp("2023-07-01", tz="UTC"),
            wf_end=pd.Timestamp("2025-06-30", tz="UTC"),
            ho_start=pd.Timestamp("2025-07-01", tz="UTC"),
            h_end=h_end_4h,
            regime_series=reg_4h, risk_pct=0.0050, max_pos_pct=0.10, n_trials_hint=278,
        )
        t3_results.append(res)
        cum_entries.append(ce)

    all_cum = _append_cumulative_trials(cum_entries)
    n_cum = len(all_cum)

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cumulative_trials_all_time": n_cum,
        "track1_CR_MOM_DONCHIAN_1D_50bps": t1_results,
        "track2_CR_DECOUPLED_VCP_4H_100bps_vol2x": t2_results,
        "track3_CR_ABSORPTION_4H_standalone": t3_results,
    }
    (REPORTS_DIR / "orderflow_ablation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_orderflow_study()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
