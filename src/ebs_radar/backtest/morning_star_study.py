"""Standalone reproducible audit of Hypothesis #17: Gold Morning Star Strategy (zerotrade_ai).

Tests the exact 3-rule strategy (Price > MA14 & MA200 + Morning Star + Buy Stop > High[3]
+ 3-candle low stop + 2R target) strictly causally with IS -> Walk-Forward -> Untouched Holdout across:
  1. Gold itself: PAXGUSDT 1H (6 years, 2021-2027, Long+Short AND Long-Only), GC=F 1H & 1D, GLD 1D (17 years)
  2. Crypto Spot (Long-Only): 1H (16 coins, 2022-2026) and 4H (61 mid-caps, 2021-2026)
  3. US Equities (Long-Only): 1H (16 liquid stocks/ETFs, 2024-2026) and 1D (36 stocks/ETFs, 2010-2026)

Includes 1,000-run FTMO Monte Carlo on REAL OOS Gold trades, multi-cost stress (0 bps / realistic spread / retail),
permanent append-only logging to reports/cumulative_trials.jsonl, and honest DSR / Luck Bar diagnostics.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.backtest.decoupled_study import ALL_MIDCAP_SYMBOLS, _csv_cache_path, _load_cached_csv
from ebs_radar.backtest.engine import Trade
from ebs_radar.backtest.intraday_swing_study import MIDCAP_1H_CACHE, MIDCAP_1H_EXTRA
from ebs_radar.backtest.metrics import (
    classify_market_regimes,
    compute_buy_and_hold_baseline,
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
    _score_is_metrics,
)
from ebs_radar.config import DATA_CACHE_DIR, REPORTS_DIR, ensure_dirs, load_config
from ebs_radar.data.fetchers import (
    fetch_binance_klines,
    fetch_yahoo_equities,
    fetch_yahoo_equities_intraday,
)
from ebs_radar.data.store import load_series
from ebs_radar.data.validator import sanitize_ohlcv
from ebs_radar.strategies.morning_star import (
    detect_morning_evening_stars,
    run_ftmo_monte_carlo,
    simulate_morning_star_trades,
)

PARAM_GRID = {
    "ma_type": ["SMA", "EMA"],
    "star_max_ratio": [0.35, 0.50],
    "order_expiry": [1, 2],
}


def _iter_combos() -> list[dict[str, Any]]:
    keys = list(PARAM_GRID.keys())
    return [dict(zip(keys, c)) for c in itertools.product(*(PARAM_GRID[k] for k in keys))]


def _max_loss_streak(trades: list[Trade]) -> int:
    best = 0
    cur = 0
    for t in sorted(trades, key=lambda x: x.exit_time):
        if t.r_multiple <= 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _load_or_fetch_gold() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}

    # 1. PAXGUSDT 1H (6 full years 2021-2027, 1:1 physical gold spot on Binance)
    paxg_p = DATA_CACHE_DIR / "PAXGUSDT_1h.csv"
    df_paxg = _load_cached_csv(paxg_p)
    if df_paxg is None or len(df_paxg) < 10000:
        df_paxg, _ = fetch_binance_klines("PAXGUSDT", interval="1h", start_date="2021-01-01")
        if not df_paxg.empty:
            df_paxg = sanitize_ohlcv(df_paxg)
            df_paxg.to_csv(paxg_p, index=True)
    if df_paxg is not None and not df_paxg.empty:
        out["PAXGUSDT_1H"] = sanitize_ohlcv(df_paxg)

    # 2. GC=F (COMEX Gold Futures) & GLD ETF on 1H (2y) & 1D (17y) via Yahoo Finance
    for sym in ("GC=F", "GLD"):
        safe = sym.replace("=", "_")
        p1d = DATA_CACHE_DIR / f"{safe}_1d.csv"
        p1h = DATA_CACHE_DIR / f"{safe}_1h.csv"
        d1 = _load_cached_csv(p1d)
        if d1 is None or len(d1) < 1000:
            d1, _ = fetch_yahoo_equities(sym, start_date="2010-01-01")
            if not d1.empty:
                d1 = sanitize_ohlcv(d1)
                d1.to_csv(p1d, index=True)
        if d1 is not None and not d1.empty:
            out[f"{safe}_1D"] = sanitize_ohlcv(d1)

        h1 = _load_cached_csv(p1h)
        if h1 is None or len(h1) < 500:
            h1, _ = fetch_yahoo_equities_intraday(sym, timeframe="1h")
            if not h1.empty:
                h1 = sanitize_ohlcv(h1)
                h1.to_csv(p1h, index=True)
        if h1 is not None and not h1.empty:
            out[f"{safe}_1H"] = sanitize_ohlcv(h1)

    return out


def _run_market_track(
    track_id: str,
    title_ar: str,
    market: str,
    timeframe: str,
    datasets: dict[str, pd.DataFrame],
    regime_1d: pd.Series | None,
    split_cfg: dict[str, Any],
    allow_short: bool,
    cost_tiers: list[tuple[str, float]],
    primary_side_cost_bps: float,
    acc_cfg: dict[str, Any],
    risk_pct: float = 0.01,
    max_hold_bars: int = 120,
    run_ftmo: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[Trade]]:
    """Run full IS -> Walk-Forward -> Untouched Holdout for Morning Star on one asset/market track."""
    init_cap = 100_000.0
    risk_usd = init_cap * risk_pct
    max_notional = init_cap * 0.50 if len(datasets) <= 2 else init_cap * 0.15

    dev_start = pd.Timestamp(split_cfg["dev_start"], tz="UTC")
    dev_end = pd.Timestamp(split_cfg["dev_end"], tz="UTC")
    wf_start = pd.Timestamp(split_cfg["wf_start"], tz="UTC")
    wf_end = pd.Timestamp(split_cfg["wf_end"], tz="UTC")
    holdout_start = pd.Timestamp(split_cfg["holdout_start"], tz="UTC")
    h_end = max(df.index[-1] for df in datasets.values())
    embargo_days = int(split_cfg["embargo_days"])
    wf_folds = _build_wf_folds(wf_start, wf_end, int(split_cfg["wf_folds"]))
    pre_ho_end = holdout_start - pd.Timedelta(days=embargo_days)

    combos = _iter_combos()
    setup_cache: dict[tuple[str, str, float], pd.DataFrame] = {}

    def _get_setups(sym: str, df: pd.DataFrame, ma_type: str, star_max: float) -> pd.DataFrame:
        k = (sym, ma_type, star_max)
        if k not in setup_cache:
            setup_cache[k] = detect_morning_evening_stars(df, ma_type=ma_type, star_max_ratio=star_max)
        return setup_cache[k]

    def _sim_universe(params: dict[str, Any], side_bps: float, s_ts: pd.Timestamp, e_ts: pd.Timestamp) -> list[Trade]:
        all_t: list[Trade] = []
        for sym, df in datasets.items():
            st = _get_setups(sym, df, params["ma_type"], params["star_max_ratio"])
            trs = simulate_morning_star_trades(
                symbol=sym, market=market, timeframe=timeframe, strategy_id=track_id,
                df=df, setups=st, side_cost_bps=side_bps,
                order_expiry=int(params["order_expiry"]), target_r=2.0,
                allow_short=allow_short, start_ts=s_ts, end_ts=e_ts,
                risk_budget_usd=risk_usd, max_notional_usd=max_notional,
                max_hold_bars=max_hold_bars, regime_series=regime_1d,
            )
            all_t.extend(trs)
        return all_t

    # 1. Pre-simulate all 8 combos once over [dev_start, pre_ho_end] at primary cost
    full_pre: dict[str, list[Trade]] = {}
    dev_records = []
    cum_entries = []
    for idx_c, p in enumerate(combos):
        pk = json.dumps(p, sort_keys=True)
        tr_all = _sim_universe(p, primary_side_cost_bps, dev_start, pre_ho_end)
        full_pre[pk] = tr_all
        tr_dev = [t for t in tr_all if t.entry_time <= dev_end]
        m_dev = compute_strategy_metrics(tr_dev, dev_start, dev_end, init_cap, risk_pct)
        sr_pt = _per_trade_sr(tr_dev)
        sig_str = f"{track_id}|{pk}|{split_cfg['dev_start']}_{split_cfg['dev_end']}"
        dev_records.append({
            "trial_id": f"{track_id}_T{idx_c+1}",
            "params": p,
            "p_key": pk,
            "dev_metrics": m_dev,
            "dev_score": round(_score_is_metrics(m_dev), 4),
        })
        cum_entries.append({
            "trial_signature": sig_str,
            "strategy_id": track_id,
            "market": market,
            "timeframe": timeframe,
            "params": p,
            "dev_window": f"{split_cfg['dev_start']}..{split_cfg['dev_end']}",
            "dev_sr_per_trade": round(sr_pt, 4),
            "dev_trades": m_dev["trades_count"],
            "dev_expectancy_r": m_dev["expectancy_r"],
        })

    neighbor_pos = sum(1 for r in dev_records if r["dev_metrics"]["expectancy_r"] > 0) / max(len(dev_records), 1)

    # 2. Walk-Forward OOS
    wf_trades: list[Trade] = []
    for f_s, f_e in wf_folds:
        train_end = f_s - pd.Timedelta(days=embargo_days)
        best_sc = -1e9
        best_p = combos[0]
        for rec in dev_records:
            tr_tr = [t for t in full_pre[rec["p_key"]] if t.entry_time <= train_end]
            m_tr = compute_strategy_metrics(tr_tr, dev_start, train_end, init_cap, risk_pct)
            sc = _score_is_metrics(m_tr)
            if sc > best_sc:
                best_sc = sc
                best_p = rec["params"]
        wf_trades.extend(_sim_universe(best_p, primary_side_cost_bps, f_s, f_e))

    wf_m = compute_strategy_metrics(wf_trades, wf_start, wf_end, init_cap, risk_pct)

    # 3. Lock ONE parameter set pre-Holdout
    best_pre_sc = -1e9
    locked_p = combos[0]
    locked_dev_m = dev_records[0]["dev_metrics"]
    for rec in dev_records:
        m_pre = compute_strategy_metrics(full_pre[rec["p_key"]], dev_start, pre_ho_end, init_cap, risk_pct)
        sc = _score_is_metrics(m_pre)
        if sc > best_pre_sc:
            best_pre_sc = sc
            locked_p = rec["params"]
            locked_dev_m = rec["dev_metrics"]

    # 4. Untouched Final Holdout
    ho_trades = _sim_universe(locked_p, primary_side_cost_bps, holdout_start, h_end)
    ho_m = compute_strategy_metrics(ho_trades, holdout_start, h_end, init_cap, risk_pct)

    comb_oos = wf_trades + ho_trades
    comb_m = compute_strategy_metrics(comb_oos, wf_start, h_end, init_cap, risk_pct)
    oos_days = max((h_end - wf_start).days, 1)

    # 5. Multi-cost sensitivity on Combined OOS + Full-period Gold sanity check
    cost_matrix: dict[str, Any] = {}
    for c_lbl, sbps in cost_tiers:
        tw = _sim_universe(locked_p, sbps, wf_start, wf_end)
        th = _sim_universe(locked_p, sbps, holdout_start, h_end)
        ta = tw + th
        ma = compute_strategy_metrics(ta, wf_start, h_end, init_cap, risk_pct)
        mw = compute_strategy_metrics(tw, wf_start, wf_end, init_cap, risk_pct)
        mh = compute_strategy_metrics(th, holdout_start, h_end, init_cap, risk_pct)
        cost_matrix[c_lbl] = {
            "round_trip_bps": round(sbps * 2.0, 1),
            "oos_trades": ma["trades_count"],
            "win_rate": ma["win_rate"],
            "payoff_ratio": ma["payoff_ratio"],
            "wf_expectancy_r": mw["expectancy_r"],
            "holdout_expectancy_r": mh["expectancy_r"],
            "oos_expectancy_r": ma["expectancy_r"],
            "profit_factor": ma["profit_factor"],
            "max_drawdown": ma["max_drawdown"],
            "max_loss_streak": _max_loss_streak(ta),
            "total_return": ma["total_return"],
            "p_value_r": ma["p_value_r"],
        }

    # Optional FTMO 1,000-trial bootstrap on REAL OOS trades
    ftmo_oos = None
    if run_ftmo:
        oos_years = max(oos_days / 365.25, 0.25)
        tpy = len(comb_oos) / oos_years
        ftmo_oos = {
            "at_primary_cost": run_ftmo_monte_carlo([t.r_multiple for t in comb_oos], risk_pct=0.01, trades_per_year=tpy),
        }
        # Also run at 0 bps gross for direct comparison with the Reel's "before costs"
        t0 = _sim_universe(locked_p, 0.0, wf_start, wf_end) + _sim_universe(locked_p, 0.0, holdout_start, h_end)
        ftmo_oos["at_0bps_gross"] = run_ftmo_monte_carlo([t.r_multiple for t in t0], risk_pct=0.01, trades_per_year=len(t0) / oos_years)

    # Pre-registered classification
    max_dd_lim = float(acc_cfg["max_oos_drawdown_crypto" if market != "us_equities" else "max_oos_drawdown_equities"]) * 100.0
    passes_all = (
        oos_days >= int(acc_cfg["min_oos_calendar_days"])
        and comb_m["trades_count"] >= int(acc_cfg["min_total_oos_trades"])
        and ho_m["trades_count"] >= int(acc_cfg["min_holdout_trades"])
        and wf_m["expectancy_r"] > float(acc_cfg["min_wf_expectancy_r"])
        and ho_m["expectancy_r"] > float(acc_cfg["min_holdout_expectancy_r"])
        and comb_m["profit_factor"] >= float(acc_cfg["min_oos_profit_factor"])
        and comb_m["max_drawdown"] <= max_dd_lim
        and neighbor_pos >= float(acc_cfg["min_neighbor_positive_ratio"])
    )
    if passes_all:
        cls = CLASS_ACCEPTED
    elif (
        comb_m["expectancy_r"] > 0.0
        and comb_m["profit_factor"] >= 1.05
        and ho_m["expectancy_r"] >= -0.05
        and comb_m["max_drawdown"] <= max_dd_lim
    ):
        cls = CLASS_NEEDS_DATA
    else:
        cls = CLASS_REJECTED

    return {
        "track_id": track_id,
        "title_ar": title_ar,
        "market": market,
        "timeframe": timeframe.upper(),
        "allow_short": allow_short,
        "symbols_count": len(datasets),
        "primary_round_trip_bps": round(primary_side_cost_bps * 2.0, 1),
        "split_window": {
            "dev": f"{split_cfg['dev_start']} → {split_cfg['dev_end']}",
            "wf_oos": f"{split_cfg['wf_start']} → {split_cfg['wf_end']}",
            "holdout_oos": f"{split_cfg['holdout_start']} → {h_end.strftime('%Y-%m-%d')}",
            "oos_days": oos_days,
        },
        "locked_params": locked_p,
        "neighbor_positive_ratio": round(neighbor_pos * 100.0, 1),
        "dev_metrics": locked_dev_m,
        "wf_oos_metrics": wf_m,
        "holdout_oos_metrics": ho_m,
        "combined_oos_metrics": comb_m,
        "max_loss_streak_oos": _max_loss_streak(comb_oos),
        "cost_comparison_oos": cost_matrix,
        "ftmo_oos_monte_carlo": ftmo_oos,
        "classification": cls,
    }, cum_entries, comb_oos


def run_morning_star_study() -> dict[str, Any]:
    ensure_dirs()
    cfg = load_config()
    acc_cfg = cfg["acceptance"]

    gold = _load_or_fetch_gold()
    print(f"[morning-star] Loaded Gold series: { {k: len(v) for k, v in gold.items()} }", flush=True)

    # Load Crypto 1H (16 coins) & 4H (61 coins)
    btc_1d = _load_cached_csv(_csv_cache_path("BTCUSDT", "1d"))
    if btc_1d is None:
        btc_1d = load_series("crypto_spot", "1d", "BTCUSDT")
    reg_btc = classify_market_regimes(btc_1d)
    spy_1d = load_series("us_equities", "1d", "SPY")
    reg_spy = classify_market_regimes(spy_1d) if spy_1d is not None else None
    reg_gold = classify_market_regimes(gold["GLD_1D"]) if "GLD_1D" in gold else None

    cr_1h: dict[str, pd.DataFrame] = {}
    for sym in cfg["universe"]["crypto_spot"]["symbols_1h"]:
        df = load_series("crypto_spot", "1h", sym)
        if df is not None and len(df) >= 250:
            cr_1h[sym] = df
    for sym in MIDCAP_1H_EXTRA:
        df = _load_cached_csv(MIDCAP_1H_CACHE / f"{sym}_1h.csv")
        if df is not None and len(df) >= 250:
            cr_1h[sym] = df

    cr_4h: dict[str, pd.DataFrame] = {}
    for sym in ALL_MIDCAP_SYMBOLS + ["STRKUSDT"]:
        df = _load_cached_csv(_csv_cache_path(sym, "4h"))
        if df is not None and len(df) >= 250:
            cr_4h[sym] = df

    eq_1h: dict[str, pd.DataFrame] = {}
    for sym in cfg["universe"]["us_equities"]["intraday_symbols"]:
        df = load_series("us_equities", "1h", sym)
        if df is not None and len(df) >= 250:
            eq_1h[sym] = df

    eq_1d: dict[str, pd.DataFrame] = {}
    for sym in cfg["universe"]["us_equities"]["etfs"] + cfg["universe"]["us_equities"]["stocks"]:
        df = load_series("us_equities", "1d", sym)
        if df is not None and len(df) >= 250:
            eq_1d[sym] = df

    tracks_spec = [
        # 1. Gold PAXGUSDT 1H (6 years, Long+Short — exact Reel claim audit!)
        (
            "MS_GOLD_PAXG_1H_LS", "الذهب 1H (PAXGUSDT — شراء + بيع كما في الفيديو)", "gold", "1h",
            {"PAXGUSDT": gold["PAXGUSDT_1H"]}, reg_gold,
            {"dev_start": "2021-03-01", "dev_end": "2023-06-30", "wf_start": "2023-07-01", "wf_end": "2025-06-30", "holdout_start": "2025-07-01", "embargo_days": 4, "wf_folds": 4},
            True, [("0bps_gross", 0.0), ("6bps_cfd_spread", 3.0), ("20bps_spot_fee", 10.0)], 3.0, 0.01, 120, True,
        ),
        # 2. Gold PAXGUSDT 1H (6 years, Long-Only — Spot)
        (
            "MS_GOLD_PAXG_1H_LONG", "الذهب 1H (PAXGUSDT — شراء فقط Spot)", "gold", "1h",
            {"PAXGUSDT": gold["PAXGUSDT_1H"]}, reg_gold,
            {"dev_start": "2021-03-01", "dev_end": "2023-06-30", "wf_start": "2023-07-01", "wf_end": "2025-06-30", "holdout_start": "2025-07-01", "embargo_days": 4, "wf_folds": 4},
            False, [("0bps_gross", 0.0), ("6bps_cfd_spread", 3.0), ("20bps_spot_fee", 10.0)], 3.0, 0.01, 120, True,
        ),
        # 3. Gold Futures GC=F + GLD 1D (17 years, Long-Only)
        (
            "MS_GOLD_GCF_GLD_1D", "الذهب اليومي 1D (GC=F وGLD — 17 سنة شراء فقط)", "gold", "1d",
            {k: v for k, v in (("GC=F", gold.get("GC_F_1D")), ("GLD", gold.get("GLD_1D"))) if v is not None}, reg_gold,
            {"dev_start": "2010-11-01", "dev_end": "2018-12-31", "wf_start": "2019-01-01", "wf_end": "2024-12-31", "holdout_start": "2025-01-01", "embargo_days": 10, "wf_folds": 6},
            False, [("0bps_gross", 0.0), ("10bps_spread", 5.0), ("22bps_etf", 11.0)], 5.0, 0.01, 45, False,
        ),
        # 4. Crypto Spot 1H (16 coins, 2022-2026, Long-Only)
        (
            "MS_CRYPTO_1H_LONG", "الكريبتو Spot 1H (16 عملة — شراء فقط)", "crypto_spot", "1h",
            cr_1h, reg_btc,
            {"dev_start": "2022-02-01", "dev_end": "2023-12-31", "wf_start": "2024-01-01", "wf_end": "2025-06-30", "holdout_start": "2025-07-01", "embargo_days": 4, "wf_folds": 4},
            False, [("0bps_gross", 0.0), ("10bps_0fee_spread", 5.0), ("50bps_std_retail", 25.0)], 0.0, 0.0075, 96, False,
        ),
        # 5. Crypto Spot 4H (61 mid-caps, 2021-2026, Long-Only)
        (
            "MS_CRYPTO_4H_LONG", "الكريبتو Spot 4H (61 عملة متوسطة — شراء فقط)", "crypto_spot", "4h",
            cr_4h, reg_btc,
            {"dev_start": "2021-03-01", "dev_end": "2023-06-30", "wf_start": "2023-07-01", "wf_end": "2025-06-30", "holdout_start": "2025-07-01", "embargo_days": 7, "wf_folds": 4},
            False, [("0bps_gross", 0.0), ("10bps_0fee_spread", 5.0), ("50bps_std_retail", 25.0)], 0.0, 0.0075, 48, False,
        ),
        # 6. US Equities 1H (16 liquid stocks/ETFs, 2024-2026, Long-Only)
        (
            "MS_EQUITIES_1H_LONG", "الأسهم الأمريكية 1H (16 سهمًا/صندوقًا — شراء فقط)", "us_equities", "1h",
            eq_1h, reg_spy,
            {"dev_start": "2024-03-01", "dev_end": "2025-03-31", "wf_start": "2025-04-01", "wf_end": "2026-03-31", "holdout_start": "2026-04-01", "embargo_days": 5, "wf_folds": 4},
            False, [("0bps_gross", 0.0), ("14bps_intraday_eq", 7.0)], 7.0, 0.0075, 65, False,
        ),
        # 7. US Equities 1D (36 stocks/ETFs, 2010-2026, 17 years, Long-Only)
        (
            "MS_EQUITIES_1D_LONG", "الأسهم الأمريكية 1D (36 سهمًا/صندوقًا — 17 سنة شراء فقط)", "us_equities", "1d",
            eq_1d, reg_spy,
            {"dev_start": "2010-11-01", "dev_end": "2018-12-31", "wf_start": "2019-01-01", "wf_end": "2024-12-31", "holdout_start": "2025-01-01", "embargo_days": 15, "wf_folds": 6},
            False, [("0bps_gross", 0.0), ("22bps_daily_eq", 11.0)], 11.0, 0.0075, 45, False,
        ),
    ]

    # Also add a quick 2-year COMEX Gold Futures GC=F 1H check if loaded
    if "GC_F_1H" in gold and len(gold["GC_F_1H"]) >= 1000:
        tracks_spec.insert(
            2,
            (
                "MS_GOLD_GCF_1H_LS", "عقود الذهب 1H (GC=F COMEX — سنتان شراء + بيع)", "gold", "1h",
                {"GC=F": gold["GC_F_1H"]}, reg_gold,
                {"dev_start": "2025-02-01", "dev_end": "2025-10-31", "wf_start": "2025-11-01", "wf_end": "2026-07-31", "holdout_start": "2026-08-01", "embargo_days": 4, "wf_folds": 3},
                True, [("0bps_gross", 0.0), ("6bps_cfd_spread", 3.0)], 3.0, 0.01, 120, False,
            ),
        )

    results: dict[str, Any] = {}
    all_cum_new: list[dict[str, Any]] = []
    oos_trades_map: dict[str, tuple[list[Trade], float, float]] = {}

    for tid, title_ar, mkt, tf, dset, reg_s, sp, allow_s, c_tiers, prim_c, r_pct, mhold, do_ftmo in tracks_spec:
        print(f"[morning-star] Evaluating {tid} ({len(dset)} symbols)...", flush=True)
        res, c_ent, oos_tr = _run_market_track(
            tid, title_ar, mkt, tf, dset, reg_s, sp, allow_s, c_tiers, prim_c, acc_cfg, r_pct, mhold, do_ftmo
        )
        results[tid] = res
        all_cum_new.extend(c_ent)
        oos_yrs = max(res["split_window"]["oos_days"] / 365.25, 0.1)
        oos_trades_map[tid] = (oos_tr, len(oos_tr) / oos_yrs, r_pct)

    # Append all new trials permanently & compute honest DSR against cumulative trial count
    all_cum = _append_cumulative_trials(all_cum_new)
    n_cum = max(len(all_cum), 1)
    dsr_bar = float(acc_cfg.get("dsr_certified_threshold", 0.95))

    for tid, res in results.items():
        trs, tpy, r_pct = oos_trades_map[tid]
        arr = np.array([t.r_multiple * r_pct for t in trs], dtype=float)
        dsr_d = deflated_sharpe_diagnostics(arr, n_trials=n_cum, trades_per_year=tpy)
        res["dsr_diagnostics"] = dsr_d
        if res["classification"] == CLASS_ACCEPTED:
            res["statistical_tier"] = TIER_STAT_CERTIFIED if dsr_d["dsr_prob"] >= dsr_bar else TIER_PAPER_ONLY
        else:
            res["statistical_tier"] = res["classification"]

    # Gold Buy & Hold reference over same 2021-2027 window
    gold_bh = None
    if "GLD_1D" in gold:
        gold_bh = {
            "GLD_2021_2026_full": compute_buy_and_hold_baseline(
                gold["GLD_1D"], pd.Timestamp("2021-03-01", tz="UTC"), gold["GLD_1D"].index[-1], 5.0
            ),
            "GLD_2023_07_to_2026_oos": compute_buy_and_hold_baseline(
                gold["GLD_1D"], pd.Timestamp("2023-07-01", tz="UTC"), gold["GLD_1D"].index[-1], 5.0
            ),
        }

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hypothesis_id": "MORNING_STAR_MA14_200",
        "cumulative_trials_all_time": n_cum,
        "new_trials_logged": len(all_cum_new),
        "gold_buy_and_hold_baseline": gold_bh,
        "tracks": results,
    }
    (REPORTS_DIR / "morning_star_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_md(report)
    return report


def _write_md(rep: dict[str, Any]) -> None:
    lines = [
        "# تقرير الفحص العلمي المستقل — استراتيجية نجمة الصباح (`Morning Star + MA14/MA200 + Buy Stop + 2R`)",
        "",
        f"- **تاريخ التقرير**: `{rep['generated_at_utc']}`",
        f"- **إجمالي التجارب التراكمية**: `{rep['cumulative_trials_all_time']}` (أُضيفت `{rep['new_trials_logged']}` تجربة).",
        "",
        "| المسار المختبر | الفريم | الاتجاه | صفقات OOS | نسبة النجاح | التوقع OOS (R) | Profit Factor | أقصى انخفاض | أطول سلسلة خسائر | DSR | التصنيف |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tid, r in rep["tracks"].items():
        c = r["combined_oos_metrics"]
        d = r["dsr_diagnostics"]
        side = "شراء+بيع" if r["allow_short"] else "شراء فقط"
        lines.append(
            f"| `{tid}` | {r['timeframe']} | {side} | {c['trades_count']} | {c['win_rate']}% | "
            f"`{c['expectancy_r']:+.4f}R` | {c['profit_factor']} | {c['max_drawdown']}% | "
            f"{r['max_loss_streak_oos']} | `{d['dsr_prob']:.4f}` | **{r['classification']}** |"
        )
    (REPORTS_DIR / "morning_star_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    rep = run_morning_star_study()
    summary = {
        "cumulative_trials": rep["cumulative_trials_all_time"],
        "gold_bh": rep["gold_buy_and_hold_baseline"],
        "tracks": {
            tid: {
                "classification": r["classification"],
                "tier": r["statistical_tier"],
                "locked_params": r["locked_params"],
                "neighbor_pos_pct": r["neighbor_positive_ratio"],
                "dev": {"n": r["dev_metrics"]["trades_count"], "wr": r["dev_metrics"]["win_rate"], "er": r["dev_metrics"]["expectancy_r"], "pf": r["dev_metrics"]["profit_factor"]},
                "wf": {"n": r["wf_oos_metrics"]["trades_count"], "wr": r["wf_oos_metrics"]["win_rate"], "er": r["wf_oos_metrics"]["expectancy_r"], "pf": r["wf_oos_metrics"]["profit_factor"]},
                "ho": {"n": r["holdout_oos_metrics"]["trades_count"], "wr": r["holdout_oos_metrics"]["win_rate"], "er": r["holdout_oos_metrics"]["expectancy_r"], "pf": r["holdout_oos_metrics"]["profit_factor"]},
                "oos": {"n": r["combined_oos_metrics"]["trades_count"], "wr": r["combined_oos_metrics"]["win_rate"], "er": r["combined_oos_metrics"]["expectancy_r"], "pf": r["combined_oos_metrics"]["profit_factor"], "dd": r["combined_oos_metrics"]["max_drawdown"], "ret": r["combined_oos_metrics"]["total_return"], "streak": r["max_loss_streak_oos"]},
                "dsr": r["dsr_diagnostics"]["dsr_prob"],
                "sr_ann": r["dsr_diagnostics"]["sr_annualized"],
                "luck_bar": r["dsr_diagnostics"]["luck_bar_annualized"],
                "cost_oos": r["cost_comparison_oos"],
                "ftmo_oos": r["ftmo_oos_monte_carlo"],
            }
            for tid, r in rep["tracks"].items()
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
