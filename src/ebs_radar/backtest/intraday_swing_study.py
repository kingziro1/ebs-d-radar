"""Standalone multi-timeframe speculative swing study (#14 4H, #15 1H, #16 15m).

Evaluates Bull-Wick Pullback-to-Trend across 4H (61 mid-caps, 2021-2026), 1H (16 coins incl. STRKUSDT,
2022-2026), and 15m (6 majors, 2024-2026) under:
  - 0 bps RT (zero commission, zero slippage — explicitly requested by user for pure gross edge)
  - 10 bps RT (0% fee + realistic limit/maker spread & slippage)
  - 50 bps RT (standard retail Binance Spot taker fee + spread + slippage)
Also includes:
  - Strict IS -> Walk-Forward (embargo) -> Untouched Holdout splits
  - Permanent logging into reports/cumulative_trials.jsonl + honest DSR / Luck Bar
  - Forensic replay on STRKUSDT 1H (Dec 12 - Dec 30, 2026)
  - Separate non-Spot diagnostic on Bear-Wick Short-Fade (down-swings)
"""

from __future__ import annotations

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.backtest.decoupled_study import (
    ALL_MIDCAP_SYMBOLS,
    _csv_cache_path,
    _load_cached_csv,
)
from ebs_radar.backtest.engine import Trade, simulate_symbol_trades
from ebs_radar.backtest.metrics import (
    classify_market_regimes,
    compute_strategy_metrics,
    deflated_sharpe_diagnostics,
)
from ebs_radar.backtest.validation import (
    CLASS_ACCEPTED,
    CLASS_NEEDS_DATA,
    CLASS_REJECTED,
    TIER_PAPER_ONLY,
    TIER_STAT_CERTIFIED,
    _append_cumulative_trials,
    _build_wf_folds,
    _per_trade_sr,
    _run_universe,
    _score_is_metrics,
)
from ebs_radar.config import DATA_CACHE_DIR, REPORTS_DIR, ensure_dirs, load_config
from ebs_radar.data.fetchers import fetch_binance_klines
from ebs_radar.data.store import load_series
from ebs_radar.data.validator import sanitize_ohlcv
from ebs_radar.strategies.base import BaseStrategy
from ebs_radar.strategies.intraday_swing import (
    CryptoSwingBullWick1H,
    CryptoSwingBullWick4H,
    CryptoSwingScalp15M,
    simulate_bear_wick_short_diagnostic,
)

MIDCAP_1H_CACHE = DATA_CACHE_DIR / "midcap_1h"
MIDCAP_1H_EXTRA = [
    "STRKUSDT", "NEARUSDT", "AAVEUSDT", "UNIUSDT",
    "OPUSDT", "APTUSDT", "INJUSDT", "PEPEUSDT",
]


def _load_or_fetch_extra_1h() -> dict[str, pd.DataFrame]:
    MIDCAP_1H_CACHE.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}

    def _work(sym: str) -> tuple[str, pd.DataFrame | None]:
        p = MIDCAP_1H_CACHE / f"{sym}_1h.csv"
        df_c = _load_cached_csv(p)
        if df_c is not None and len(df_c) >= 500:
            # Quick incremental top-up from last cached date if >24h old
            last_dt = df_c.index[-1]
            if (dt.datetime.now(dt.timezone.utc) - last_dt.to_pydatetime()).total_seconds() < 12 * 3600:
                return sym, df_c
            inc, _ = fetch_binance_klines(sym, interval="1h", start_date=(last_dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            if not inc.empty:
                df_m = sanitize_ohlcv(pd.concat([df_c, inc]))
                df_m.to_csv(p, index=True)
                return sym, df_m
            return sym, df_c
        start_d = "2024-01-01"
        df, _ = fetch_binance_klines(sym, interval="1h", start_date=start_d)
        if not df.empty:
            df = sanitize_ohlcv(df)
            df.to_csv(p, index=True)
            return sym, df
        return sym, None

    with ThreadPoolExecutor(max_workers=8) as ex:
        for f in as_completed([ex.submit(_work, s) for s in MIDCAP_1H_EXTRA]):
            s, df = f.result()
            if df is not None and len(df) >= 300:
                out[s] = df
    return out


def _ensure_strk_4h() -> pd.DataFrame | None:
    p = _csv_cache_path("STRKUSDT", "4h")
    df_c = _load_cached_csv(p)
    if df_c is not None and len(df_c) > 500:
        return df_c
    df, _ = fetch_binance_klines("STRKUSDT", interval="4h", start_date="2024-01-01")
    if not df.empty:
        df = sanitize_ohlcv(df)
        df.to_csv(p, index=True)
        return df
    return None


def _evaluate_one_strategy(
    strat: BaseStrategy,
    datasets: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame,
    regime_1d: pd.Series,
    split_cfg: dict[str, Any],
    min_dv: float,
    min_hist: int,
    acc_cfg: dict[str, Any],
    init_cap: float = 100_000.0,
    risk_pct: float = 0.0050,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[Trade]]:
    """Run full chronological IS -> Walk-Forward -> Untouched Holdout at 0 bps primary + 10/50 bps stress."""
    dev_start = pd.Timestamp(split_cfg["dev_start"], tz="UTC")
    dev_end = pd.Timestamp(split_cfg["dev_end"], tz="UTC")
    wf_start = pd.Timestamp(split_cfg["wf_start"], tz="UTC")
    wf_end = pd.Timestamp(split_cfg["wf_end"], tz="UTC")
    holdout_start = pd.Timestamp(split_cfg["holdout_start"], tz="UTC")
    h_end = max(df.index[-1] for df in datasets.values())
    embargo_days = int(split_cfg["embargo_days"])
    wf_folds = _build_wf_folds(wf_start, wf_end, int(split_cfg["wf_folds"]))

    all_idx = sorted(set().union(*(df.index for df in datasets.values())))
    regime_tf = regime_1d.reindex(pd.DatetimeIndex(all_idx), method="ffill").fillna("تذبذب")

    risk_usd = init_cap * risk_pct
    max_notional = init_cap * 0.12
    combos = strat.meta.iter_param_combos()
    sig_cache: dict[tuple[str, str], pd.DataFrame] = {}

    # 1. Pre-simulate each combo ONCE over [dev_start, pre_ho_end] at 0 bps.
    # Because engine.py allows open trades to finish naturally past end_ts, filtering
    # `t.entry_time <= train_end` is bit-for-bit identical to re-running [dev_start, train_end],
    # while eliminating 5x redundant multi-million-bar Python loops.
    pre_ho_end = holdout_start - pd.Timedelta(days=embargo_days)
    full_pre_trades_by_combo: dict[str, list[Trade]] = {}
    dev_records = []
    cum_entries = []
    for idx_c, params in enumerate(combos):
        p_key = json.dumps(params, sort_keys=True)
        tr_all_pre, _ = _run_universe(
            strat, datasets, bench_df, params, 0.0, min_dv, min_hist,
            dev_start, pre_ho_end, risk_usd, max_notional, regime_tf, sig_cache,
        )
        full_pre_trades_by_combo[p_key] = tr_all_pre
        tr_dev = [t for t in tr_all_pre if t.entry_time <= dev_end]
        m_dev = compute_strategy_metrics(tr_dev, dev_start, dev_end, init_cap, risk_pct)
        sr_pt = _per_trade_sr(tr_dev)
        sig_str = f"{strat.meta.strategy_id}|{p_key}|{split_cfg['dev_start']}_{split_cfg['dev_end']}|0bps"
        dev_records.append({
            "trial_id": f"{strat.meta.strategy_id}_T{idx_c+1}",
            "params": params,
            "p_key": p_key,
            "dev_metrics": m_dev,
            "dev_score": round(_score_is_metrics(m_dev), 4),
        })
        cum_entries.append({
            "trial_signature": sig_str,
            "strategy_id": strat.meta.strategy_id,
            "market": "crypto_spot",
            "timeframe": strat.meta.timeframe,
            "params": params,
            "dev_window": f"{split_cfg['dev_start']}..{split_cfg['dev_end']}",
            "dev_sr_per_trade": round(sr_pt, 4),
            "dev_trades": m_dev["trades_count"],
            "dev_expectancy_r": m_dev["expectancy_r"],
        })

    neighbor_pos = sum(1 for r in dev_records if r["dev_metrics"]["expectancy_r"] > 0) / max(len(dev_records), 1)

    # 2. Walk-Forward OOS (0 bps primary)
    wf_trades: list[Trade] = []
    for f_start, f_end in wf_folds:
        train_end = f_start - pd.Timedelta(days=embargo_days)
        best_sc = -1e9
        best_p = combos[0]
        for rec in dev_records:
            tr_tr = [t for t in full_pre_trades_by_combo[rec["p_key"]] if t.entry_time <= train_end]
            m_tr = compute_strategy_metrics(tr_tr, dev_start, train_end, init_cap, risk_pct)
            sc = _score_is_metrics(m_tr)
            if sc > best_sc:
                best_sc = sc
                best_p = rec["params"]
        tr_f, _ = _run_universe(
            strat, datasets, bench_df, best_p, 0.0, min_dv, min_hist,
            f_start, f_end, risk_usd, max_notional, regime_tf, sig_cache,
        )
        wf_trades.extend(tr_f)

    wf_metrics_0 = compute_strategy_metrics(wf_trades, wf_start, wf_end, init_cap, risk_pct)

    # 3. Lock ONE parameter set strictly pre-Holdout
    best_pre_sc = -1e9
    locked_p = combos[0]
    locked_dev_m = dev_records[0]["dev_metrics"]
    for rec in dev_records:
        tr_pre = full_pre_trades_by_combo[rec["p_key"]]
        m_pre = compute_strategy_metrics(tr_pre, dev_start, pre_ho_end, init_cap, risk_pct)
        sc = _score_is_metrics(m_pre)
        if sc > best_pre_sc:
            best_pre_sc = sc
            locked_p = rec["params"]
            locked_dev_m = rec["dev_metrics"]

    # 4. Untouched Final Holdout (0 bps primary)
    ho_trades, ho_exp = _run_universe(
        strat, datasets, bench_df, locked_p, 0.0, min_dv, min_hist,
        holdout_start, h_end, risk_usd, max_notional, regime_tf, sig_cache,
    )
    ho_metrics_0 = compute_strategy_metrics(ho_trades, holdout_start, h_end, init_cap, risk_pct, ho_exp)

    comb_oos_0 = wf_trades + ho_trades
    comb_metrics_0 = compute_strategy_metrics(comb_oos_0, wf_start, h_end, init_cap, risk_pct)
    oos_days = max((h_end - wf_start).days, 1)

    # 5. Cost Comparison Matrix on Combined OOS: 0 bps (no fee/slip), 10 bps RT (0% fee + spread), 50 bps RT (standard retail)
    cost_matrix: dict[str, Any] = {}
    for label, side_bps in (("0bps_gross", 0.0), ("10bps_0fee_spread", 5.0), ("50bps_std_retail", 25.0)):
        t_wf, _ = _run_universe(
            strat, datasets, bench_df, locked_p, side_bps, min_dv, min_hist,
            wf_start, wf_end, risk_usd, max_notional, regime_tf, sig_cache,
        )
        t_ho, _ = _run_universe(
            strat, datasets, bench_df, locked_p, side_bps, min_dv, min_hist,
            holdout_start, h_end, risk_usd, max_notional, regime_tf, sig_cache,
        )
        m_all = compute_strategy_metrics(t_wf + t_ho, wf_start, h_end, init_cap, risk_pct)
        m_wf_c = compute_strategy_metrics(t_wf, wf_start, wf_end, init_cap, risk_pct)
        m_ho_c = compute_strategy_metrics(t_ho, holdout_start, h_end, init_cap, risk_pct)
        cost_matrix[label] = {
            "round_trip_bps": round(side_bps * 2.0, 1),
            "oos_trades": m_all["trades_count"],
            "win_rate": m_all["win_rate"],
            "payoff_ratio": m_all["payoff_ratio"],
            "wf_expectancy_r": m_wf_c["expectancy_r"],
            "holdout_expectancy_r": m_ho_c["expectancy_r"],
            "oos_expectancy_r": m_all["expectancy_r"],
            "profit_factor": m_all["profit_factor"],
            "max_drawdown": m_all["max_drawdown"],
            "total_return": m_all["total_return"],
            "trades_per_month": m_all["trades_per_month"],
            "p_value_r": m_all["p_value_r"],
        }

    # Pre-registered classification evaluated at 0 bps (requested) AND at 10 bps realistic 0%-fee spread
    max_dd_lim = float(acc_cfg["max_oos_drawdown_crypto"]) * 100.0
    c10 = cost_matrix["10bps_0fee_spread"]
    passes_0bps = (
        oos_days >= int(acc_cfg["min_oos_calendar_days"])
        and comb_metrics_0["trades_count"] >= int(acc_cfg["min_total_oos_trades"])
        and ho_metrics_0["trades_count"] >= int(acc_cfg["min_holdout_trades"])
        and wf_metrics_0["expectancy_r"] > float(acc_cfg["min_wf_expectancy_r"])
        and ho_metrics_0["expectancy_r"] > float(acc_cfg["min_holdout_expectancy_r"])
        and comb_metrics_0["profit_factor"] >= float(acc_cfg["min_oos_profit_factor"])
        and comb_metrics_0["max_drawdown"] <= max_dd_lim
        and neighbor_pos >= float(acc_cfg["min_neighbor_positive_ratio"])
    )
    passes_10bps = passes_0bps and (c10["oos_expectancy_r"] > 0.05 and c10["holdout_expectancy_r"] > 0.0 and c10["profit_factor"] >= 1.15)

    if passes_10bps:
        cls = CLASS_ACCEPTED
    elif passes_0bps:
        cls = CLASS_NEEDS_DATA  # passes only at impossible 0-spread; sensitive to 10 bps spread
    elif (
        comb_metrics_0["expectancy_r"] > 0.0
        and comb_metrics_0["profit_factor"] >= 1.05
        and ho_metrics_0["expectancy_r"] >= -0.05
    ):
        cls = CLASS_NEEDS_DATA
    else:
        cls = CLASS_REJECTED

    return {
        "strategy_id": strat.meta.strategy_id,
        "name_ar": strat.meta.name_ar,
        "timeframe": strat.meta.timeframe.upper(),
        "symbols_count": len(datasets),
        "split_window": {
            "dev": f"{split_cfg['dev_start']} → {split_cfg['dev_end']}",
            "wf_oos": f"{split_cfg['wf_start']} → {split_cfg['wf_end']}",
            "holdout_oos": f"{split_cfg['holdout_start']} → {h_end.strftime('%Y-%m-%d')}",
            "oos_days": oos_days,
        },
        "locked_params": locked_p,
        "neighbor_positive_ratio_0bps": round(neighbor_pos * 100.0, 1),
        "dev_metrics_0bps": locked_dev_m,
        "wf_oos_0bps": wf_metrics_0,
        "holdout_oos_0bps": ho_metrics_0,
        "combined_oos_0bps": comb_metrics_0,
        "cost_comparison_oos": cost_matrix,
        "passes_0bps_bar": passes_0bps,
        "passes_10bps_0fee_spread_bar": passes_10bps,
        "classification": cls,
    }, cum_entries, comb_oos_0


def run_intraday_swing_study() -> dict[str, Any]:
    ensure_dirs()
    cfg = load_config()
    acc_cfg = cfg["acceptance"]
    risk_pct = 0.0050

    # Load 1D BTC regime
    btc_1d = _load_cached_csv(_csv_cache_path("BTCUSDT", "1d"))
    if btc_1d is None:
        btc_1d = load_series("crypto_spot", "1d", "BTCUSDT")
    regime_1d = classify_market_regimes(btc_1d)
    btc_4h = _load_cached_csv(_csv_cache_path("BTCUSDT", "4h"))

    # Dataset 1: 4H Mid-caps (60 cached + STRKUSDT)
    ds_4h: dict[str, pd.DataFrame] = {}
    for sym in ALL_MIDCAP_SYMBOLS:
        df = _load_cached_csv(_csv_cache_path(sym, "4h"))
        if df is not None and len(df) >= 250:
            ds_4h[sym] = df
    strk_4h = _ensure_strk_4h()
    if strk_4h is not None:
        ds_4h["STRKUSDT"] = strk_4h

    # Dataset 2: 1H (8 cached majors 2022-2026 + 8 active mid-caps incl. STRKUSDT 2024-2026)
    print("[intraday-study] Loading/fetching 1H datasets (8 majors + 8 mid-caps incl. STRKUSDT)...", flush=True)
    ds_1h: dict[str, pd.DataFrame] = {}
    for sym in cfg["universe"]["crypto_spot"]["symbols_1h"]:
        df = load_series("crypto_spot", "1h", sym)
        if df is not None and len(df) >= 250:
            ds_1h[sym] = df
    extra_1h = _load_or_fetch_extra_1h()
    ds_1h.update(extra_1h)
    btc_1h = ds_1h.get("BTCUSDT", btc_4h)

    # Dataset 3: 15m (6 cached liquid majors 2024-2026)
    ds_15m: dict[str, pd.DataFrame] = {}
    for sym in cfg["universe"]["crypto_spot"]["symbols_15m"]:
        df = load_series("crypto_spot", "15m", sym)
        if df is not None and len(df) >= 300:
            ds_15m[sym] = df
    btc_15m = ds_15m.get("BTCUSDT", btc_1h)

    print(f"[intraday-study] Loaded: 4H={len(ds_4h)} coins, 1H={len(ds_1h)} coins, 15m={len(ds_15m)} coins", flush=True)

    # Compute exact median swing stats across 4H mid-caps (2024-2026) without outlier distortion
    all_up_swings, all_dn_swings = [], []
    for sym, df in ds_4h.items():
        sub = df[df.index >= "2024-01-01"]
        if len(sub) < 500:
            continue
        highs = sub["high"].to_numpy(dtype=float)
        lows = sub["low"].to_numpy(dtype=float)
        d = 0
        ext = float(sub["close"].iloc[0])
        pivs = []
        for i in range(len(sub)):
            if d == 0:
                if highs[i] >= ext * 1.10: pivs.append(ext); d = 1; ext = highs[i]
                elif lows[i] <= ext * 0.90: pivs.append(ext); d = -1; ext = lows[i]
            elif d == 1:
                if highs[i] > ext: ext = highs[i]
                elif lows[i] <= ext * 0.90: pivs.append(ext); d = -1; ext = lows[i]
            else:
                if lows[i] < ext: ext = lows[i]
                elif highs[i] >= ext * 1.10: pivs.append(ext); d = 1; ext = highs[i]
        for j in range(1, len(pivs)):
            pct = (pivs[j] / pivs[j - 1] - 1.0) * 100.0
            if pct > 0: all_up_swings.append(pct)
            else: all_dn_swings.append(pct)

    swing_stats = {
        "threshold_pct": 10.0,
        "coins_analyzed": len(ds_4h),
        "total_up_swings_3yr": len(all_up_swings),
        "total_dn_swings_3yr": len(all_dn_swings),
        "median_up_swing_pct": round(float(np.median(all_up_swings)), 1) if all_up_swings else 0.0,
        "median_dn_swing_pct": round(float(np.median(all_dn_swings)), 1) if all_dn_swings else 0.0,
        "avg_waves_per_coin_per_month_each_dir": round(len(all_up_swings) / max(len(ds_4h) * 35.5, 1.0), 2),
    }

    # Evaluate #14 (4H), #15 (1H), #16 (15m)
    specs = [
        (
            CryptoSwingBullWick4H(), ds_4h, btc_4h,
            {"dev_start": "2021-03-01", "dev_end": "2023-06-30", "wf_start": "2023-07-01", "wf_end": "2025-06-30", "holdout_start": "2025-07-01", "embargo_days": 7, "wf_folds": 4},
            1_000_000.0, 220,
        ),
        (
            CryptoSwingBullWick1H(), ds_1h, btc_1h,
            {"dev_start": "2022-02-01", "dev_end": "2023-12-31", "wf_start": "2024-01-01", "wf_end": "2025-06-30", "holdout_start": "2025-07-01", "embargo_days": 4, "wf_folds": 4},
            2_000_000.0, 220,
        ),
        (
            CryptoSwingScalp15M(), ds_15m, btc_15m,
            {"dev_start": "2024-01-15", "dev_end": "2024-12-31", "wf_start": "2025-01-01", "wf_end": "2025-12-31", "holdout_start": "2026-01-01", "embargo_days": 2, "wf_folds": 4},
            10_000_000.0, 220,
        ),
    ]

    results: dict[str, Any] = {}
    all_new_cum: list[dict[str, Any]] = []
    oos_trades_by_id: dict[str, tuple[list[Trade], float]] = {}

    for strat, dset, bdf, sp, mdv, mhist in specs:
        print(f"[intraday-study] Evaluating {strat.meta.strategy_id} ({len(dset)} symbols)...", flush=True)
        res, c_entries, oos_tr = _evaluate_one_strategy(strat, dset, bdf, regime_1d, sp, mdv, mhist, acc_cfg, 100_000.0, risk_pct)
        results[strat.meta.strategy_id] = res
        all_new_cum.extend(c_entries)
        oos_years = max(res["split_window"]["oos_days"] / 365.25, 0.1)
        oos_trades_by_id[strat.meta.strategy_id] = (oos_tr, len(oos_tr) / oos_years)

    # Append all 22 trials permanently to cumulative ledger & compute honest DSR
    all_cum = _append_cumulative_trials(all_new_cum)
    n_cum = max(len(all_cum), 1)
    dsr_bar = float(acc_cfg.get("dsr_certified_threshold", 0.95))

    for sid, res in results.items():
        trs, tpy = oos_trades_by_id[sid]
        arr = np.array([t.r_multiple * risk_pct for t in trs], dtype=float)
        dsr_d = deflated_sharpe_diagnostics(arr, n_trials=n_cum, trades_per_year=tpy)
        res["dsr_diagnostics_0bps"] = dsr_d
        if res["classification"] == CLASS_ACCEPTED:
            res["statistical_tier"] = TIER_STAT_CERTIFIED if dsr_d["dsr_prob"] >= dsr_bar else TIER_PAPER_ONLY
        else:
            res["statistical_tier"] = res["classification"]

    # Non-Spot Diagnostic: Bear-Wick Short Fade on OOS (4H 61 coins & 1H 16 coins) at 0 bps vs 10 bps vs 50 bps
    short_diag: dict[str, Any] = {}
    for label, dset, s_ts in (
        ("4H_61_midcaps_2023_2026", ds_4h, pd.Timestamp("2023-07-01", tz="UTC")),
        ("1H_16_coins_2024_2026", ds_1h, pd.Timestamp("2024-01-01", tz="UTC")),
    ):
        per_cost = {}
        for c_lbl, sbps in (("0bps", 0.0), ("10bps_RT", 5.0), ("50bps_RT", 25.0)):
            all_rs: list[float] = []
            for sym, df in dset.items():
                all_rs.extend(simulate_bear_wick_short_diagnostic(df, side_cost_bps=sbps, start_ts=s_ts))
            if all_rs:
                a = np.array(all_rs, dtype=float)
                w, l = a[a > 0], a[a <= 0]
                pf = float(w.sum() / abs(l.sum())) if len(l) and abs(l.sum()) > 1e-9 else 0.0
                per_cost[c_lbl] = {
                    "trades": int(len(a)),
                    "win_rate": round(float((a > 0).mean() * 100.0), 1),
                    "expectancy_r": round(float(a.mean()), 4),
                    "profit_factor": round(pf, 3),
                }
            else:
                per_cost[c_lbl] = {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "profit_factor": 0.0}
        short_diag[label] = per_cost

    # Forensic Replay on STRKUSDT 1H (Dec 12 - Dec 30, 2026) using locked 1H params
    strk_replay: dict[str, Any] = {"available": False}
    if "STRKUSDT" in ds_1h:
        sdf = ds_1h["STRKUSDT"]
        s1h = CryptoSwingBullWick1H()
        lp1 = results["CR_SWING_BULLWICK_1H"]["locked_params"]
        sig_s = s1h.generate_signals(sdf, btc_1h, lp1, min_dollar_vol=2_000_000.0, min_history_bars=220)
        tr_s, _ = simulate_symbol_trades(
            "STRKUSDT", "crypto_spot", "1h", s1h.meta.strategy_id, sdf, sig_s,
            side_cost_bps=0.0, start_ts=pd.Timestamp("2026-12-12", tz="UTC"),
            end_ts=sdf.index[-1], risk_budget_usd=500.0, max_notional_usd=12000.0,
        )
        strk_replay = {
            "available": True,
            "window": "2026-12-12 → 2026-12-30",
            "locked_params_used": lp1,
            "trades_count": len(tr_s),
            "sum_r_0bps": round(sum(t.r_multiple for t in tr_s), 2),
            "win_rate": round(sum(1 for t in tr_s if t.r_multiple > 0) / max(len(tr_s), 1) * 100.0, 1),
            "trades": [
                {
                    "entry_time": t.entry_time.strftime("%m-%d %H:%M"),
                    "exit_time": t.exit_time.strftime("%m-%d %H:%M"),
                    "entry_px": round(t.entry_price, 5),
                    "exit_px": round(t.exit_price, 5),
                    "ret_pct": round(t.return_pct * 100.0, 1),
                    "r_mult": round(t.r_multiple, 2),
                    "exit_reason": t.exit_reason,
                }
                for t in tr_s
            ],
        }

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cumulative_trials_all_time": n_cum,
        "new_trials_logged": len(all_new_cum),
        "midcap_swing_repeatability_3yr": swing_stats,
        "strategies": results,
        "non_spot_short_fade_diagnostic": short_diag,
        "strk_dec2026_1h_replay": strk_replay,
    }

    (REPORTS_DIR / "intraday_swing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_md(report)
    return report


def _write_md(rep: dict[str, Any]) -> None:
    lines = [
        "# تقرير الاختبار التاريخي للمضاربة اللحظية/التأرجحية (`4H` و`1H` و`15m` — بدون عمولة مقابل الانزلاق)",
        "",
        f"- **تاريخ التقرير**: `{rep['generated_at_utc']}`",
        f"- **إجمالي التجارب التراكمية المسجلة**: `{rep['cumulative_trials_all_time']}` (أُضيفت `{rep['new_trials_logged']}` تجارب جديدة).",
        "",
        "## 1. ملخص النتائج خارج العينة (`OOS`) بمستويات التكلفة الثلاثة",
        "",
        "| الاستراتيجية | الفريم | العملات | التصنيف | OOS صفقات | `0 bps` (بدون عمولة) E[R] / PF | `10 bps` (0% عمولة + سبريد) E[R] / PF | `50 bps` (عمولة قياسية) E[R] / PF | DSR (`0 bps`) |",
        "|---|---|---:|---|---:|---|---|---|---|",
    ]
    for sid, r in rep["strategies"].items():
        c0 = r["cost_comparison_oos"]["0bps_gross"]
        c10 = r["cost_comparison_oos"]["10bps_0fee_spread"]
        c50 = r["cost_comparison_oos"]["50bps_std_retail"]
        dsr = r["dsr_diagnostics_0bps"]["dsr_prob"]
        lines.append(
            f"| `{sid}` | {r['timeframe']} | {r['symbols_count']} | {r['classification']} | {c0['oos_trades']} | "
            f"`{c0['oos_expectancy_r']:+.4f}R` / `{c0['profit_factor']}` | "
            f"`{c10['oos_expectancy_r']:+.4f}R` / `{c10['profit_factor']}` | "
            f"`{c50['oos_expectancy_r']:+.4f}R` / `{c50['profit_factor']}` | `{dsr:.4f}` |"
        )
    lines += [
        "",
        "## 2. التشخيص المنفصل لبيع القمم الممتدة (`Bear-Wick Short-Fade` — خارج نطاق Spot)",
        "",
    ]
    for k, v in rep["non_spot_short_fade_diagnostic"].items():
        lines.append(f"- **`{k}`**: `0 bps` → `{v['0bps']['trades']}` صفقة، `E[R]={v['0bps']['expectancy_r']:+.4f}R` (`PF={v['0bps']['profit_factor']}`) | `10 bps` → `E[R]={v['10bps_RT']['expectancy_r']:+.4f}R` | `50 bps` → `E[R]={v['50bps_RT']['expectancy_r']:+.4f}R`")
    (REPORTS_DIR / "intraday_swing_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    r = run_intraday_swing_study()
    print(json.dumps(r, indent=2, ensure_ascii=False))
