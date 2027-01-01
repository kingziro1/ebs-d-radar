"""Standalone reproducible backtest study for Hypothesis #13 (CR_DECOUPLED_VCP_4H).

Strictly separates this exploratory mid-cap hypothesis from the core 12 strategies while enforcing
identical scientific standards:
- Real Binance Spot 4H closed candles (with taker_buy_quote_vol / taker_buy_ratio)
- Stratified 88-coin mid-cap universe explicitly including beaten-down sectors (Gaming, Legacy, DeFi)
- Chronological splits: Dev (2021-03..2023-06) -> Walk-Forward 4-fold w/ 7d embargo (2023-07..2025-06)
  -> Untouched Final Holdout (2025-07..2026-12)
- Realistic mid-cap execution costs: 50 bps/side (100 bps RT) base + 1.5x (150 bps) & 2.0x (200 bps) stress
- Append-only logging into reports/cumulative_trials.jsonl for honest DSR / Luck Bar accounting
- Portfolio-level simulation with concurrent slot caps and BTC-regime adaptive risk sizing
"""

from __future__ import annotations

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.backtest.engine import Trade, simulate_symbol_trades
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
    _run_universe,
    _score_is_metrics,
)
from ebs_radar.config import DATA_CACHE_DIR, REPORTS_DIR, ensure_dirs, load_config
from ebs_radar.data.fetchers import fetch_binance_klines
from ebs_radar.data.validator import sanitize_ohlcv, validate_series
from ebs_radar.strategies.decoupled_vcp import CryptoDecoupledVCP4H
from ebs_radar.strategies.indicators import sma

MIDCAP_CACHE_DIR = DATA_CACHE_DIR / "midcap_4h"

# Documented stratified Binance Spot mid/small-cap universe (60 active USDT pairs across 5 sectors)
# Deliberately includes heavily drawn-down sectors (Gaming/Metaverse, Legacy L1, 2021 DeFi) to curb selection bias.
# Note: 4 delisted pairs checked prior to run (PERPUSDT, ICXUSDT, LRCUSDT, STORJUSDT) are unavailable on Binance public API.
SECTOR_UNIVERSE: dict[str, list[str]] = {
    "DeFi": [
        "AAVEUSDT", "UNIUSDT", "CRVUSDT", "SUSHIUSDT", "COMPUSDT", "YFIUSDT",
        "1INCHUSDT", "DYDXUSDT", "SNXUSDT", "LDOUSDT", "CAKEUSDT", "RUNEUSDT",
    ],
    "L1_L2": [
        "AVAXUSDT", "DOTUSDT", "ATOMUSDT", "NEARUSDT", "ALGOUSDT", "ICPUSDT",
        "EGLDUSDT", "FLOWUSDT", "HBARUSDT", "VETUSDT", "NEOUSDT", "KAVAUSDT",
        "ROSEUSDT", "OPUSDT", "APTUSDT", "INJUSDT",
    ],
    "Gaming_Metaverse": [
        "MANAUSDT", "SANDUSDT", "AXSUSDT", "GALAUSDT", "ENJUSDT", "CHZUSDT",
        "THETAUSDT", "ALICEUSDT", "YGGUSDT", "SUPERUSDT", "CHRUSDT", "APEUSDT",
    ],
    "Infra_Legacy": [
        "LINKUSDT", "FILUSDT", "GRTUSDT", "ARUSDT", "ANKRUSDT", "BATUSDT",
        "BANDUSDT", "API3USDT", "RLCUSDT", "COTIUSDT", "ZECUSDT", "DASHUSDT",
        "ETCUSDT", "XLMUSDT", "JASMYUSDT",
    ],
    "Recent_Catalyst": [
        "FRAXUSDT", "PEPEUSDT", "WLDUSDT", "ENAUSDT", "TAOUSDT",
    ],
}

DELISTED_UNAVAILABLE = ["PERPUSDT", "ICXUSDT", "LRCUSDT", "STORJUSDT"]

ALL_MIDCAP_SYMBOLS: list[str] = [s for syms in SECTOR_UNIVERSE.values() for s in syms]
SYMBOL_TO_SECTOR: dict[str, str] = {s: sec for sec, syms in SECTOR_UNIVERSE.items() for s in syms}

# Pre-registered chronological split & cost assumptions (locked in docs/HYPOTHESES.md)
STUDY_FETCH_START = "2021-01-01"
STUDY_DEV_START = "2021-03-01"
STUDY_DEV_END = "2023-06-30"
STUDY_WF_START = "2023-07-01"
STUDY_WF_END = "2025-06-30"
STUDY_WF_FOLDS = 4
STUDY_EMBARGO_DAYS = 7
STUDY_HOLDOUT_START = "2025-07-01"

MIDCAP_BASE_SIDE_COST_BPS = 50.0  # 100 bps round-trip (10 fee + 15 half-spread + 25 slippage)
MIN_DOLLAR_VOL_MIDCAP = 1_000_000.0
MIN_HISTORY_BARS_4H = 240


def _csv_cache_path(symbol: str, interval: str = "4h") -> Path:
    return MIDCAP_CACHE_DIR / f"{symbol}_{interval}.csv"


def _load_cached_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        if "close_time" in df.columns:
            df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
        return df
    except Exception:
        return None


def fetch_or_load_midcap_data(refresh: bool = False) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fetch/cache 4H closed klines (with taker_buy_ratio) for mid-cap universe + BTCUSDT 4H/1D."""
    ensure_dirs()
    MIDCAP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = dt.datetime.now(dt.timezone.utc)

    symbols_to_fetch = ["BTCUSDT"] + ALL_MIDCAP_SYMBOLS
    datasets: dict[str, pd.DataFrame] = {}
    audit_rows: list[dict[str, Any]] = []
    failed_symbols: list[str] = []

    def _worker(sym: str) -> tuple[str, pd.DataFrame, dict[str, Any]]:
        p = _csv_cache_path(sym, "4h")
        if p.exists() and not refresh:
            df_c = _load_cached_csv(p)
            if df_c is not None and "taker_buy_ratio" in df_c.columns and len(df_c) > 0:
                return sym, df_c, {"symbol": sym, "cached": True, "bars": len(df_c)}
        df, meta = fetch_binance_klines(sym, interval="4h", start_date=STUDY_FETCH_START)
        if not df.empty:
            df.to_csv(p, index=True)
        return sym, df, meta

    done_n = 0
    total_n = len(symbols_to_fetch)
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_worker, sym): sym for sym in symbols_to_fetch}
        for fut in as_completed(futs):
            sym, df, meta = fut.result()
            done_n += 1
            if done_n % 10 == 0 or done_n == total_n:
                print(f"[midcap-fetch] {done_n}/{total_n} loaded (latest={sym}, bars={len(df)})", flush=True)
            if df.empty or len(df) < 100:
                failed_symbols.append(sym)
                continue
            df = sanitize_ohlcv(df)
            aud = validate_series(df, sym, "crypto_spot", "4h", MIN_DOLLAR_VOL_MIDCAP, stale_hours=6.0)
            audit_rows.append(aud)
            datasets[sym] = df

    # Fetch BTCUSDT 1D for macro regime classification (BTC > SMA100)
    btc_1d_path = _csv_cache_path("BTCUSDT", "1d")
    btc_1d = _load_cached_csv(btc_1d_path) if not refresh else None
    if btc_1d is None or btc_1d.empty:
        btc_1d, _ = fetch_binance_klines("BTCUSDT", interval="1d", start_date="2020-06-01")
        if not btc_1d.empty:
            btc_1d.to_csv(btc_1d_path, index=True)

    btc_4h = datasets.pop("BTCUSDT")
    ok_count = sum(1 for a in audit_rows if a["status"] == "OK")
    warn_count = sum(1 for a in audit_rows if a["status"] == "WARNING")
    fail_count = sum(1 for a in audit_rows if a["status"] == "FAILED")

    audit_summary = {
        "source": "Binance Public Data API (data-api.binance.vision/api/v3/klines, 4H closed candles + taker_buy_quote_vol)",
        "fetched_at_utc": now_utc.isoformat(),
        "requested_symbols": len(ALL_MIDCAP_SYMBOLS),
        "loaded_symbols": len(datasets),
        "failed_symbols": failed_symbols,
        "delisted_unavailable_declared": DELISTED_UNAVAILABLE,
        "audit_pass": ok_count,
        "audit_warn": warn_count,
        "audit_fail": fail_count,
        "earliest_bar_utc": min(df.index[0] for df in datasets.values()).isoformat(),
        "latest_bar_utc": max(df.index[-1] for df in datasets.values()).isoformat(),
    }
    return datasets, btc_4h, btc_1d, audit_summary


def simulate_midcap_portfolio(
    trades: list[Trade],
    btc_1d: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    initial_capital: float = 100_000.0,
    max_open_positions: int = 4,
    risk_pct_bull: float = 0.0050,
    risk_pct_bear: float = 0.0035,
    max_pos_pct: float = 0.10,
) -> dict[str, Any]:
    """Portfolio-level chronological simulation with concurrent position cap and BTC-regime risk sizing."""
    btc_sma100 = sma(btc_1d["close"], 100)
    btc_bull_1d = (btc_1d["close"] > btc_sma100).shift(1).fillna(False)

    ordered = sorted(trades, key=lambda t: (t.entry_time, t.symbol))
    equity = initial_capital
    peak = equity
    max_dd = 0.0
    active: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    skipped_capacity = 0
    skipped_dup = 0

    for t in ordered:
        # Settle all positions that exited on or before t.entry_time
        still_open = []
        for pos in active:
            if pos["exit_time"] <= t.entry_time:
                equity += pos["pnl_usd"]
                if equity > peak:
                    peak = equity
                dd = (peak - equity) / peak if peak > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd
            else:
                still_open.append(pos)
        active = still_open

        if any(p["symbol"] == t.symbol for p in active):
            skipped_dup += 1
            continue
        if len(active) >= max_open_positions:
            skipped_capacity += 1
            continue

        # Adaptive risk by causal BTC 1D regime
        day_key = t.entry_time.normalize()
        idx_pos = btc_bull_1d.index.searchsorted(day_key, side="right") - 1
        is_btc_bull = bool(btc_bull_1d.iloc[idx_pos]) if idx_pos >= 0 else False
        risk_pct = risk_pct_bull if is_btc_bull else risk_pct_bear

        risk_usd = equity * risk_pct
        max_notional = equity * max_pos_pct
        shares = min(risk_usd / max(t.risk_per_share, 1e-9), max_notional / max(t.entry_price, 1e-9))
        eff_risk_usd = shares * t.risk_per_share
        pnl_usd = eff_risk_usd * t.r_multiple

        pos_rec = {
            "symbol": t.symbol,
            "sector": SYMBOL_TO_SECTOR.get(t.symbol, "Other"),
            "entry_time": t.entry_time,
            "exit_time": t.exit_time,
            "r_multiple": t.r_multiple,
            "risk_pct_used": risk_pct,
            "btc_bull": is_btc_bull,
            "pnl_usd": pnl_usd,
            "exit_reason": t.exit_reason,
        }
        active.append(pos_rec)
        accepted.append(pos_rec)

    # Settle remaining open positions
    for pos in sorted(active, key=lambda p: p["exit_time"]):
        equity += pos["pnl_usd"]
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    days = max((end_ts - start_ts).days, 1)
    years = max(days / 365.25, 0.1)
    total_ret = (equity / initial_capital) - 1.0
    cagr = (equity / initial_capital) ** (1.0 / years) - 1.0 if equity > 0 else -1.0
    rs = np.array([a["r_multiple"] for a in accepted], dtype=float) if accepted else np.array([])
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and abs(losses.sum()) > 1e-9 else (9.99 if len(wins) else 0.0)

    return {
        "executed_trades": len(accepted),
        "skipped_capacity": skipped_capacity,
        "skipped_duplicate_symbol": skipped_dup,
        "win_rate": round(float((rs > 0).mean() * 100.0), 2) if len(rs) else 0.0,
        "expectancy_r": round(float(rs.mean()), 4) if len(rs) else 0.0,
        "profit_factor": round(min(pf, 99.0), 3),
        "total_return_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "final_equity_usd": round(equity, 2),
    }


def _compute_equal_weight_midcap_baseline(
    datasets: dict[str, pd.DataFrame],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    side_cost_bps: float = MIDCAP_BASE_SIDE_COST_BPS,
) -> dict[str, Any]:
    """Compute simple equal-weight buy-and-hold return across coins available at start_ts."""
    cost_frac = side_cost_bps / 10000.0
    rets = []
    for sym, df in datasets.items():
        sub = df[(df.index >= start_ts) & (df.index <= end_ts)]
        if len(sub) < 60:
            continue
        # Only coins trading near start_ts (within first 15 days) to avoid late-listing skew
        if (sub.index[0] - start_ts).days > 15:
            continue
        p0 = float(sub["open"].iloc[0]) * (1.0 + cost_frac)
        p1 = float(sub["close"].iloc[-1]) * (1.0 - cost_frac)
        rets.append((p1 / p0) - 1.0)
    if not rets:
        return {"coins_count": 0, "mean_return_pct": 0.0, "median_return_pct": 0.0}
    arr = np.array(rets, dtype=float)
    return {
        "coins_count": int(len(arr)),
        "mean_return_pct": round(float(arr.mean() * 100.0), 2),
        "median_return_pct": round(float(np.median(arr) * 100.0), 2),
        "pct_positive_coins": round(float((arr > 0).mean() * 100.0), 1),
    }


def _btc_regime_split_stats(trades: list[Trade], btc_1d: pd.DataFrame) -> dict[str, Any]:
    btc_sma100 = sma(btc_1d["close"], 100)
    btc_bull_1d = (btc_1d["close"] > btc_sma100).shift(1).fillna(False)
    buckets: dict[str, list[float]] = {"BTC_above_SMA100": [], "BTC_below_SMA100": []}
    for t in trades:
        idx_pos = btc_bull_1d.index.searchsorted(t.entry_time.normalize(), side="right") - 1
        is_bull = bool(btc_bull_1d.iloc[idx_pos]) if idx_pos >= 0 else False
        buckets["BTC_above_SMA100" if is_bull else "BTC_below_SMA100"].append(t.r_multiple)

    out: dict[str, Any] = {}
    for k, vals in buckets.items():
        if not vals:
            out[k] = {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "profit_factor": 0.0}
            continue
        arr = np.array(vals, dtype=float)
        w = arr[arr > 0]
        l = arr[arr <= 0]
        pf = float(w.sum() / abs(l.sum())) if len(l) and abs(l.sum()) > 1e-9 else (9.99 if len(w) else 0.0)
        out[k] = {
            "trades": int(len(arr)),
            "win_rate": round(float((arr > 0).mean() * 100.0), 1),
            "expectancy_r": round(float(arr.mean()), 4),
            "profit_factor": round(min(pf, 99.0), 3),
        }
    return out


def _sector_breakdown(trades: list[Trade]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sec in SECTOR_UNIVERSE.keys():
        rs = [t.r_multiple for t in trades if SYMBOL_TO_SECTOR.get(t.symbol) == sec]
        if not rs:
            out[sec] = {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "profit_factor": 0.0}
            continue
        arr = np.array(rs, dtype=float)
        w = arr[arr > 0]
        l = arr[arr <= 0]
        pf = float(w.sum() / abs(l.sum())) if len(l) and abs(l.sum()) > 1e-9 else (9.99 if len(w) else 0.0)
        out[sec] = {
            "trades": int(len(arr)),
            "win_rate": round(float((arr > 0).mean() * 100.0), 1),
            "expectancy_r": round(float(arr.mean()), 4),
            "profit_factor": round(min(pf, 99.0), 3),
        }
    return out


def _exit_reason_breakdown(trades: list[Trade]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in trades:
        counts[t.exit_reason] = counts.get(t.exit_reason, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def run_decoupled_vcp_study(refresh_data: bool = False) -> dict[str, Any]:
    """Execute complete standalone backtest & forensic diagnostic for CR_DECOUPLED_VCP_4H."""
    ensure_dirs()
    cfg = load_config()
    acc_cfg = cfg["acceptance"]
    init_cap = float(cfg["portfolio"]["initial_capital_usd"])
    risk_pct = 0.0050  # 0.50% per trade for mid-cap research track
    risk_usd = init_cap * risk_pct
    max_notional = init_cap * 0.10

    datasets, btc_4h, btc_1d, audit_summary = fetch_or_load_midcap_data(refresh=refresh_data)
    strat = CryptoDecoupledVCP4H()
    combos = strat.meta.iter_param_combos()

    dev_start = pd.Timestamp(STUDY_DEV_START, tz="UTC")
    dev_end = pd.Timestamp(STUDY_DEV_END, tz="UTC")
    wf_start = pd.Timestamp(STUDY_WF_START, tz="UTC")
    wf_end = pd.Timestamp(STUDY_WF_END, tz="UTC")
    holdout_start = pd.Timestamp(STUDY_HOLDOUT_START, tz="UTC")
    h_end = max(df.index[-1] for df in datasets.values())
    wf_folds = _build_wf_folds(wf_start, wf_end, STUDY_WF_FOLDS)

    # Causal regime series aligned to 4H bars
    regime_1d = classify_market_regimes(btc_1d)
    all_idx = sorted(set().union(*(df.index for df in datasets.values())))
    regime_4h = regime_1d.reindex(pd.DatetimeIndex(all_idx), method="ffill").fillna("تذبذب")

    sig_cache: dict[tuple[str, str], pd.DataFrame] = {}

    # 1. Log ALL 8 pre-registered trials on Development (IS)
    dev_records: list[dict[str, Any]] = []
    cum_new_entries: list[dict[str, Any]] = []
    for idx_c, params in enumerate(combos):
        tr_dev, exp_dev = _run_universe(
            strat, datasets, btc_4h, params, MIDCAP_BASE_SIDE_COST_BPS,
            MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H,
            dev_start, dev_end, risk_usd, max_notional, regime_4h, sig_cache,
        )
        m_dev = compute_strategy_metrics(tr_dev, dev_start, dev_end, init_cap, risk_pct, exp_dev)
        sr_pt = _per_trade_sr(tr_dev)
        sig_str = f"{strat.meta.strategy_id}|{json.dumps(params, sort_keys=True)}|{STUDY_DEV_START}_{STUDY_DEV_END}"
        rec = {
            "trial_id": f"{strat.meta.strategy_id}_T{idx_c+1}",
            "trial_signature": sig_str,
            "params": params,
            "dev_sr_per_trade": round(sr_pt, 4),
            "dev_metrics": m_dev,
            "dev_score": round(_score_is_metrics(m_dev), 4),
        }
        dev_records.append(rec)
        cum_new_entries.append(
            {
                "trial_signature": sig_str,
                "strategy_id": strat.meta.strategy_id,
                "market": "crypto_spot",
                "timeframe": "4h",
                "params": params,
                "dev_window": f"{STUDY_DEV_START}..{STUDY_DEV_END}",
                "dev_sr_per_trade": round(sr_pt, 4),
                "dev_trades": m_dev["trades_count"],
                "dev_expectancy_r": m_dev["expectancy_r"],
            }
        )

    neighbor_positive_ratio = (
        sum(1 for r in dev_records if r["dev_metrics"]["expectancy_r"] > 0) / max(len(dev_records), 1)
    )

    # 2. Expanding Walk-Forward Validation with 7-day embargo
    wf_trades_all: list[Trade] = []
    wf_fold_details: list[dict[str, Any]] = []
    for f_idx, (f_start, f_end) in enumerate(wf_folds):
        train_end = f_start - pd.Timedelta(days=STUDY_EMBARGO_DAYS)
        best_sc = -1e9
        best_params = combos[0]
        for params in combos:
            tr_tr, exp_tr = _run_universe(
                strat, datasets, btc_4h, params, MIDCAP_BASE_SIDE_COST_BPS,
                MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H,
                dev_start, train_end, risk_usd, max_notional, regime_4h, sig_cache,
            )
            m_tr = compute_strategy_metrics(tr_tr, dev_start, train_end, init_cap, risk_pct, exp_tr)
            sc = _score_is_metrics(m_tr)
            if sc > best_sc:
                best_sc = sc
                best_params = params

        tr_fold, exp_fold = _run_universe(
            strat, datasets, btc_4h, best_params, MIDCAP_BASE_SIDE_COST_BPS,
            MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H,
            f_start, f_end, risk_usd, max_notional, regime_4h, sig_cache,
        )
        m_fold = compute_strategy_metrics(tr_fold, f_start, f_end, init_cap, risk_pct, exp_fold)
        wf_trades_all.extend(tr_fold)
        wf_fold_details.append(
            {
                "fold": f_idx + 1,
                "train_end_before_embargo": train_end.strftime("%Y-%m-%d"),
                "oos_start": f_start.strftime("%Y-%m-%d"),
                "oos_end": f_end.strftime("%Y-%m-%d"),
                "selected_params": best_params,
                "metrics": m_fold,
            }
        )

    wf_metrics = compute_strategy_metrics(wf_trades_all, wf_start, wf_end, init_cap, risk_pct)

    # 3. Lock ONE final parameter set strictly before Holdout (<= 2025-06-23)
    pre_holdout_end = holdout_start - pd.Timedelta(days=STUDY_EMBARGO_DAYS)
    best_pre_sc = -1e9
    locked_params = combos[0]
    locked_dev_metrics = dev_records[0]["dev_metrics"]
    for rec in dev_records:
        params = rec["params"]
        tr_pre, exp_pre = _run_universe(
            strat, datasets, btc_4h, params, MIDCAP_BASE_SIDE_COST_BPS,
            MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H,
            dev_start, pre_holdout_end, risk_usd, max_notional, regime_4h, sig_cache,
        )
        m_pre = compute_strategy_metrics(tr_pre, dev_start, pre_holdout_end, init_cap, risk_pct, exp_pre)
        sc = _score_is_metrics(m_pre)
        if sc > best_pre_sc:
            best_pre_sc = sc
            locked_params = params
            locked_dev_metrics = rec["dev_metrics"]

    # 4. Single untouched Final Holdout evaluation (2025-07-01 .. 2026-12-29)
    holdout_trades, holdout_exp = _run_universe(
        strat, datasets, btc_4h, locked_params, MIDCAP_BASE_SIDE_COST_BPS,
        MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H,
        holdout_start, h_end, risk_usd, max_notional, regime_4h, sig_cache,
    )
    holdout_metrics = compute_strategy_metrics(holdout_trades, holdout_start, h_end, init_cap, risk_pct, holdout_exp)

    combined_oos_trades = wf_trades_all + holdout_trades
    combined_oos_metrics = compute_strategy_metrics(combined_oos_trades, wf_start, h_end, init_cap, risk_pct)
    oos_calendar_days = max((h_end - wf_start).days, 1)
    oos_years = max(oos_calendar_days / 365.25, 0.1)

    # 5. Cost Stress Test (100 bps, 150 bps, 200 bps RT — plus 50 bps large-cap reference)
    cost_stress: dict[str, Any] = {}
    for label, mult in (("0.5x_ref", 0.5), ("1.0x", 1.0), ("1.5x", 1.5), ("2.0x", 2.0)):
        c_bps = MIDCAP_BASE_SIDE_COST_BPS * mult
        tr_wf_c, _ = _run_universe(
            strat, datasets, btc_4h, locked_params, c_bps,
            MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H,
            wf_start, wf_end, risk_usd, max_notional, regime_4h, sig_cache,
        )
        tr_ho_c, _ = _run_universe(
            strat, datasets, btc_4h, locked_params, c_bps,
            MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H,
            holdout_start, h_end, risk_usd, max_notional, regime_4h, sig_cache,
        )
        m_c = compute_strategy_metrics(tr_wf_c + tr_ho_c, wf_start, h_end, init_cap, risk_pct)
        cost_stress[label] = {
            "side_cost_bps": round(c_bps, 1),
            "round_trip_bps": round(c_bps * 2.0, 1),
            "trades_count": m_c["trades_count"],
            "expectancy_r": m_c["expectancy_r"],
            "profit_factor": m_c["profit_factor"],
            "total_return": m_c["total_return"],
            "max_drawdown": m_c["max_drawdown"],
        }

    # 6. Append permanently to cumulative trial ledger & compute honest DSR / Luck Bar
    all_cum_trials = _append_cumulative_trials(cum_new_entries)
    n_cumulative_trials = max(len(all_cum_trials), 1)
    bonferroni_alpha = round(0.05 / n_cumulative_trials, 6)
    oos_r_arr = np.array([t.r_multiple * risk_pct for t in combined_oos_trades], dtype=float)
    dsr_diag = deflated_sharpe_diagnostics(
        oos_r_arr,
        n_trials=n_cumulative_trials,
        trades_per_year=len(combined_oos_trades) / oos_years,
    )

    # 7. Pre-Registered Acceptance Evaluation (exact same bar as core strategies!)
    min_oos_days = int(acc_cfg.get("min_oos_calendar_days", 180))
    max_dd_limit = float(acc_cfg["max_oos_drawdown_crypto"]) * 100.0
    dsr_cert_bar = float(acc_cfg.get("dsr_certified_threshold", 0.95))

    passes_coverage = oos_calendar_days >= min_oos_days
    passes_sample = (
        combined_oos_metrics["trades_count"] >= int(acc_cfg["min_total_oos_trades"])
        and holdout_metrics["trades_count"] >= int(acc_cfg["min_holdout_trades"])
    )
    passes_wf = wf_metrics["expectancy_r"] > float(acc_cfg["min_wf_expectancy_r"])
    passes_ho = holdout_metrics["expectancy_r"] > float(acc_cfg["min_holdout_expectancy_r"])
    passes_pf = combined_oos_metrics["profit_factor"] >= float(acc_cfg["min_oos_profit_factor"])
    passes_dd = combined_oos_metrics["max_drawdown"] <= max_dd_limit
    passes_cost15 = cost_stress["1.5x"]["expectancy_r"] > 0.0
    passes_neighbors = neighbor_positive_ratio >= float(acc_cfg["min_neighbor_positive_ratio"])

    reasons_ar: list[str] = []
    if not passes_coverage:
        reasons_ar.append(f"تغطية OOS ({oos_calendar_days} يومًا) دون الحد ({min_oos_days} يومًا)")
    if not passes_sample:
        reasons_ar.append(f"حجم العينة خارج العينة غير كافٍ ({combined_oos_metrics['trades_count']} إجمالي / {holdout_metrics['trades_count']} في Holdout)")
    if not passes_wf:
        reasons_ar.append(f"توقع Walk-Forward ({wf_metrics['expectancy_r']:+.3f}R) دون الحد (+{acc_cfg['min_wf_expectancy_r']}R)")
    if not passes_ho:
        reasons_ar.append(f"توقع الاختبار النهائي Holdout ({holdout_metrics['expectancy_r']:+.3f}R) غير موجب")
    if not passes_pf:
        reasons_ar.append(f"Profit Factor خارج العينة ({combined_oos_metrics['profit_factor']:.2f}) دون {acc_cfg['min_oos_profit_factor']}")
    if not passes_dd:
        reasons_ar.append(f"أقصى انخفاض ({combined_oos_metrics['max_drawdown']:.1f}%) تجاوز السقف ({max_dd_limit:.0f}%)")
    if not passes_cost15:
        reasons_ar.append(f"التوقع غير موجب تحت 1.5x تكاليف (150 bps RT: {cost_stress['1.5x']['expectancy_r']:+.3f}R)")
    if not passes_neighbors:
        reasons_ar.append(f"ثبات المعلمات ضعيف ({neighbor_positive_ratio*100:.0f}% موجبة فقط)")

    if all([passes_coverage, passes_sample, passes_wf, passes_ho, passes_pf, passes_dd, passes_cost15, passes_neighbors]):
        classification = CLASS_ACCEPTED
        reasons_ar.append("اجتازت جميع معايير القبول المسبقة خارج العينة بتكلفة 100 bps واختبار إجهاد 150 bps.")
        stat_tier = TIER_STAT_CERTIFIED if dsr_diag["dsr_prob"] >= dsr_cert_bar else TIER_PAPER_ONLY
    elif (
        combined_oos_metrics["expectancy_r"] > 0.0
        and combined_oos_metrics["profit_factor"] >= 1.05
        and holdout_metrics["expectancy_r"] >= -0.05
        and passes_dd
    ):
        classification = CLASS_NEEDS_DATA
        stat_tier = CLASS_NEEDS_DATA
    else:
        classification = CLASS_REJECTED
        stat_tier = CLASS_REJECTED

    # 8. Portfolio simulation, baselines, BTC-regime & sector diagnostics
    portfolio_oos = simulate_midcap_portfolio(combined_oos_trades, btc_1d, wf_start, h_end, init_cap)
    portfolio_holdout = simulate_midcap_portfolio(holdout_trades, btc_1d, holdout_start, h_end, init_cap)
    btc_split_oos = _btc_regime_split_stats(combined_oos_trades, btc_1d)
    sector_oos = _sector_breakdown(combined_oos_trades)
    exit_reasons_oos = _exit_reason_breakdown(combined_oos_trades)

    baselines = {
        "btc_buy_and_hold_wf": compute_buy_and_hold_baseline(btc_1d, wf_start, wf_end, 25.0),
        "btc_buy_and_hold_holdout": compute_buy_and_hold_baseline(btc_1d, holdout_start, h_end, 25.0),
        "midcap_equal_weight_wf": _compute_equal_weight_midcap_baseline(datasets, wf_start, wf_end),
        "midcap_equal_weight_holdout": _compute_equal_weight_midcap_baseline(datasets, holdout_start, h_end),
    }

    # 9. Forensic Case Study on FRAXUSDT (Dec 15 - Dec 29, 2026) & Live Scan across all 88 mid-caps
    frax_diag: dict[str, Any] = {"available": False}
    if "FRAXUSDT" in datasets:
        fdf = datasets["FRAXUSDT"]
        fsig = strat.generate_signals(fdf, btc_4h, locked_params, MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H)
        dec_mask = fdf.index >= pd.Timestamp("2026-12-15", tz="UTC")
        sub_df = fdf[dec_mask]
        sub_sig = fsig[dec_mask]
        frax_trades, _ = simulate_symbol_trades(
            "FRAXUSDT", "crypto_spot", "4h", strat.meta.strategy_id, fdf, fsig,
            MIDCAP_BASE_SIDE_COST_BPS,
            start_ts=pd.Timestamp("2026-12-15", tz="UTC"), end_ts=h_end,
            risk_budget_usd=risk_usd, max_notional_usd=max_notional, regime_series=regime_4h,
        )
        frax_diag = {
            "available": True,
            "history_start_utc": fdf.index[0].isoformat(),
            "bars_total": int(len(fdf)),
            "eligible_bars_dec15_29": int(sub_sig["eligible"].sum()),
            "entry_signals_dec15_29": [ts.isoformat() for ts in sub_sig.index[sub_sig["entry_signal"]]],
            "anti_chase_blocked_dec15_29": [ts.isoformat() for ts in sub_sig.index[sub_sig["anti_chase_blocked"]]],
            "latest_close": float(fdf["close"].iloc[-1]),
            "latest_bar_utc": fdf.index[-1].isoformat(),
            "simulated_trades": [
                {
                    "signal_time": t.signal_time.isoformat(),
                    "entry_time": t.entry_time.isoformat(),
                    "exit_time": t.exit_time.isoformat(),
                    "entry_price": round(t.entry_price, 5),
                    "exit_price": round(t.exit_price, 5),
                    "r_multiple": round(t.r_multiple, 3),
                    "return_pct": round(t.return_pct * 100.0, 2),
                    "exit_reason": t.exit_reason,
                }
                for t in frax_trades
            ],
        }

    # Live latest-closed-bar scan across all mid-caps (diagnostic preview only!)
    live_preview: list[dict[str, Any]] = []
    for sym, df in sorted(datasets.items()):
        snap = strat.evaluate_latest(sym, df, btc_4h, locked_params, MIN_DOLLAR_VOL_MIDCAP, MIN_HISTORY_BARS_4H)
        if snap is not None:
            live_preview.append(
                {
                    "symbol": snap.symbol,
                    "sector": SYMBOL_TO_SECTOR.get(snap.symbol, "Other"),
                    "status": snap.status,
                    "closed_price": snap.closed_price,
                    "closed_bar_time_utc": snap.closed_bar_time_utc,
                    "trigger_zone": snap.trigger_zone,
                    "invalidation_text": snap.invalidation_text,
                    "target_rr_text": snap.target_rr_text,
                    "short_reason": snap.short_reason,
                    "details": snap.details,
                }
            )

    # Top winning & losing OOS trades for forensic transparency
    top_winners = sorted(combined_oos_trades, key=lambda t: t.r_multiple, reverse=True)[:5]
    top_losers = sorted(combined_oos_trades, key=lambda t: t.r_multiple)[:5]

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hypothesis_id": strat.meta.strategy_id,
        "name_ar": strat.meta.name_ar,
        "name_en": strat.meta.name_en,
        "data_audit": audit_summary,
        "split_window": {
            "fetch_start": STUDY_FETCH_START,
            "dev": f"{STUDY_DEV_START} → {STUDY_DEV_END}",
            "wf_oos": f"{STUDY_WF_START} → {STUDY_WF_END} ({STUDY_WF_FOLDS} folds, embargo {STUDY_EMBARGO_DAYS}d)",
            "holdout_oos": f"{STUDY_HOLDOUT_START} → {h_end.strftime('%Y-%m-%d')}",
            "oos_calendar_days": oos_calendar_days,
            "base_side_cost_bps": MIDCAP_BASE_SIDE_COST_BPS,
            "base_round_trip_bps": MIDCAP_BASE_SIDE_COST_BPS * 2.0,
        },
        "locked_params": locked_params,
        "trials_tested_this_hypothesis": len(combos),
        "cumulative_trials_all_time": n_cumulative_trials,
        "bonferroni_alpha": bonferroni_alpha,
        "neighbor_positive_ratio": round(neighbor_positive_ratio * 100.0, 1),
        "dev_grid": [
            {
                "trial_id": r["trial_id"],
                "params": r["params"],
                "trades": r["dev_metrics"]["trades_count"],
                "win_rate": r["dev_metrics"]["win_rate"],
                "expectancy_r": r["dev_metrics"]["expectancy_r"],
                "profit_factor": r["dev_metrics"]["profit_factor"],
                "max_dd": r["dev_metrics"]["max_drawdown"],
                "score": r["dev_score"],
            }
            for r in dev_records
        ],
        "dev_metrics": locked_dev_metrics,
        "wf_oos_metrics": wf_metrics,
        "wf_folds": wf_fold_details,
        "holdout_oos_metrics": holdout_metrics,
        "combined_oos_metrics": combined_oos_metrics,
        "dsr_diagnostics": dsr_diag,
        "cost_stress": cost_stress,
        "portfolio_oos": portfolio_oos,
        "portfolio_holdout": portfolio_holdout,
        "btc_regime_split_oos": btc_split_oos,
        "sector_breakdown_oos": sector_oos,
        "exit_reasons_oos": exit_reasons_oos,
        "baselines": baselines,
        "classification": classification,
        "statistical_tier": stat_tier,
        "classification_reasons": reasons_ar,
        "frax_forensic_dec2026": frax_diag,
        "live_closed_bar_preview": live_preview,
        "sample_extremes_oos": {
            "top_5_winners": [
                {
                    "symbol": t.symbol,
                    "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
                    "r_multiple": round(t.r_multiple, 2),
                    "return_pct": round(t.return_pct * 100.0, 1),
                    "exit_reason": t.exit_reason,
                }
                for t in top_winners
            ],
            "top_5_losers": [
                {
                    "symbol": t.symbol,
                    "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
                    "r_multiple": round(t.r_multiple, 2),
                    "return_pct": round(t.return_pct * 100.0, 1),
                    "exit_reason": t.exit_reason,
                }
                for t in top_losers
            ],
        },
        "limitations_ar": [
            f"تحيز البقاء الجزئي: تم استبعاد 4 عملات مشطوبة من API العام لـ Binance ({', '.join(DELISTED_UNAVAILABLE)}) بالإضافة لعملات منهارة أقدم مثل LUNA/FTT، رغم إدراج قطاعات متضررة بشدة (-80% إلى -95%) كالألعاب وDeFi القديم.",
            "الانزلاق الفعلي في العملات متوسطة السيولة قد يتجاوز 100 bps أثناء شموع الاختراق المفاجئة، لذا يُعدّ اجتياز اختبار إجهاد 150 bps شرطًا أساسيًا.",
            "عند لمس الوقف والهدف في نفس شمعة 4H يتم افتراض ضرب الوقف أولًا (افتراض محافظ معلن).",
        ],
    }

    (REPORTS_DIR / "decoupled_vcp_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_markdown_report(report)
    return report


def _write_markdown_report(r: dict[str, Any]) -> None:
    dsr = r["dsr_diagnostics"]
    oos = r["combined_oos_metrics"]
    wf = r["wf_oos_metrics"]
    ho = r["holdout_oos_metrics"]
    dev = r["dev_metrics"]
    pf_oos = r["portfolio_oos"]
    btc_s = r["btc_regime_split_oos"]

    lines = [
        f"# تقرير الاختبار التاريخي المستقل — `{r['hypothesis_id']}`",
        "",
        f"> **الاسم**: {r['name_ar']}  ",
        f"> **التصنيف العملي**: **{r['classification']}**  ",
        f"> **التصنيف الإحصائي**: **{r['statistical_tier']}**  ",
        f"> **تاريخ التقرير**: `{r['generated_at_utc']}`",
        "",
        "## 1. نطاق البيانات وجودتها",
        f"- **المصدر**: {r['data_audit']['source']}",
        f"- **العينة**: `{r['data_audit']['loaded_symbols']}` عملة متوسطة السيولة عبر 5 قطاعات (`DeFi`, `L1/L2`, `Gaming`, `Infra/Legacy`, `Recent`) — `PASS={r['data_audit']['audit_pass']}`, `WARN={r['data_audit']['audit_warn']}`, `FAIL={r['data_audit']['audit_fail']}`.",
        f"- **التغطية**: `{r['data_audit']['earliest_bar_utc'][:10]}` → `{r['data_audit']['latest_bar_utc'][:10]}`.",
        f"- **التقسيم الزمني**: التطوير `{r['split_window']['dev']}` | Walk-Forward `{r['split_window']['wf_oos']}` | Holdout `{r['split_window']['holdout_oos']}`.",
        f"- **التكاليف الأساسية**: `{r['split_window']['base_side_cost_bps']} bps`/جهة (`{r['split_window']['base_round_trip_bps']} bps` ذهابًا وإيابًا).",
        f"- **المعلمات المقفلة قبل Holdout**: `{json.dumps(r['locked_params'])}` (ثبات الجيران على التطوير: `{r['neighbor_positive_ratio']}%`).",
        "",
        "## 2. ملخص الأداء (التمييز الصريح بين التطوير وخارج العينة)",
        "",
        "| المرحلة | الصفقات | نسبة النجاح | متوسط ربح/خسارة | التوقع (R) | Profit Factor | أقصى انخفاض | العائد | التعرض | فرص/شهر |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| التطوير (IS) | {dev['trades_count']} | {dev['win_rate']}% | {dev['payoff_ratio']} | {dev['expectancy_r']:+.4f}R | {dev['profit_factor']} | {dev['max_drawdown']}% | {dev['total_return']:+.1f}% | {dev['exposure_pct']}% | {dev['trades_per_month']} |",
        f"| Walk-Forward OOS | {wf['trades_count']} | {wf['win_rate']}% | {wf['payoff_ratio']} | {wf['expectancy_r']:+.4f}R | {wf['profit_factor']} | {wf['max_drawdown']}% | {wf['total_return']:+.1f}% | {wf['exposure_pct']}% | {wf['trades_per_month']} |",
        f"| الاختبار النهائي (Holdout) | {ho['trades_count']} | {ho['win_rate']}% | {ho['payoff_ratio']} | {ho['expectancy_r']:+.4f}R | {ho['profit_factor']} | {ho['max_drawdown']}% | {ho['total_return']:+.1f}% | {ho['exposure_pct']}% | {ho['trades_per_month']} |",
        f"| **إجمالي خارج العينة (OOS)** | **{oos['trades_count']}** | **{oos['win_rate']}%** | **{oos['payoff_ratio']}** | **{oos['expectancy_r']:+.4f}R** | **{oos['profit_factor']}** | **{oos['max_drawdown']}%** | **{oos['total_return']:+.1f}%** | **{oos['exposure_pct']}%** | **{oos['trades_per_month']}** |",
        "",
        "## 3. الدلالة الإحصائية وتعدد الاختبارات (العداد التراكمي)",
        f"- إجمالي التجارب التراكمية المسجلة: **`{r['cumulative_trials_all_time']}`** تجربة (أُضيفت `{r['trials_tested_this_hypothesis']}` تجارب لهذه الفرضية).",
        f"- Sharpe السنوي خارج العينة: **`{dsr['sr_annualized']}`** مقابل عتبة الحظ `Luck Bar (SR*)`: **`{dsr['luck_bar_annualized']}`**.",
        f"- `Deflated Sharpe Ratio (DSR)`: **`{dsr['dsr_prob']:.4f}`** (عتبة الاعتماد الإحصائي: `0.95`).",
        f"- `p-value` أحادي الجانب: `{oos['p_value_r']}` (عتبة `Bonferroni α = {r['bonferroni_alpha']}`).",
        "",
        "## 4. حساسية التكاليف (خارج العينة)",
        "",
        "| معامل التكلفة | تكلفة ذهاب وإياب | الصفقات | التوقع (R) | Profit Factor | أقصى انخفاض | العائد |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, cs in r["cost_stress"].items():
        lines.append(
            f"| `{k}` | {cs['round_trip_bps']} bps | {cs['trades_count']} | {cs['expectancy_r']:+.4f}R | {cs['profit_factor']} | {cs['max_drawdown']}% | {cs['total_return']:+.1f}% |"
        )

    lines += [
        "",
        "## 5. الأداء حسب نظام بيتكوين (هل تنجح فعليًا عند هبوط BTC؟)",
        f"- **`BTC > SMA100`**: `{btc_s['BTC_above_SMA100']['trades']}` صفقة | نجاح `{btc_s['BTC_above_SMA100']['win_rate']}%` | توقع `{btc_s['BTC_above_SMA100']['expectancy_r']:+.4f}R` | PF `{btc_s['BTC_above_SMA100']['profit_factor']}`",
        f"- **`BTC <= SMA100`**: `{btc_s['BTC_below_SMA100']['trades']}` صفقة | نجاح `{btc_s['BTC_below_SMA100']['win_rate']}%` | توقع `{btc_s['BTC_below_SMA100']['expectancy_r']:+.4f}R` | PF `{btc_s['BTC_below_SMA100']['profit_factor']}`",
        "",
        "## 6. محاكاة المحفظة المجمعة (حد 4 صفقات متزامنة ومخاطرة تكيفية)",
        f"- الصفقات المنفذة (OOS): `{pf_oos['executed_trades']}` (تم تجاوز `{pf_oos['skipped_capacity']}` بسبب امتلاء المراكز).",
        f"- التوقع: `{pf_oos['expectancy_r']:+.4f}R` | PF: `{pf_oos['profit_factor']}` | العائد الإجمالي: `{pf_oos['total_return_pct']:+.2f}%` | أقصى انخفاض: `{pf_oos['max_drawdown_pct']:.2f}%`.",
        "",
        "## 7. أسباب التصنيف والقيود المعلنة",
    ]
    for reason in r["classification_reasons"]:
        lines.append(f"- {reason}")
    lines.append("")
    for lim in r["limitations_ar"]:
        lines.append(f"- ⚠️ {lim}")

    (REPORTS_DIR / "decoupled_vcp_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    rep = run_decoupled_vcp_study(refresh_data=False)
    print(json.dumps({
        "classification": rep["classification"],
        "statistical_tier": rep["statistical_tier"],
        "locked_params": rep["locked_params"],
        "loaded_symbols": rep["data_audit"]["loaded_symbols"],
        "dev": rep["dev_metrics"],
        "wf_oos": rep["wf_oos_metrics"],
        "holdout_oos": rep["holdout_oos_metrics"],
        "combined_oos": rep["combined_oos_metrics"],
        "dsr": rep["dsr_diagnostics"],
        "cost_stress": rep["cost_stress"],
        "btc_regime_split_oos": rep["btc_regime_split_oos"],
        "portfolio_oos": rep["portfolio_oos"],
        "frax_forensic": rep["frax_forensic_dec2026"],
        "live_preview_count": len(rep["live_closed_bar_preview"]),
        "reasons": rep["classification_reasons"],
    }, indent=2, ensure_ascii=False))
