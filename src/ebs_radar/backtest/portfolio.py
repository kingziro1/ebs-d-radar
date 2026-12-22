"""Combined multi-strategy portfolio simulator with synchronized signals, capital caps, heat limits, and correlation control."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.backtest.engine import Trade
from ebs_radar.backtest.metrics import compute_strategy_metrics
from ebs_radar.backtest.validation import CLASS_ACCEPTED, CLASS_NEEDS_DATA


def _build_return_matrix(data_by_market_tf: dict[tuple[str, str], dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Daily return matrix across all 1D symbols for causal rolling correlation checks."""
    cols: dict[str, pd.Series] = {}
    for (mkt, tf), dmap in data_by_market_tf.items():
        if tf != "1d":
            continue
        for sym, df in dmap.items():
            cols[sym] = df["close"].pct_change()
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).sort_index()


def simulate_combined_portfolio(
    config: dict[str, Any],
    strategy_results: dict[str, Any],
    oos_trades_map: dict[str, list[Trade]],
    data_by_market_tf: dict[tuple[str, str], dict[str, pd.DataFrame]],
    include_needs_data_if_empty: bool = False,
) -> dict[str, Any]:
    """Simulate a capital-constrained, correlation-aware combined portfolio over OOS (WF + Holdout)."""
    p_cfg = config["portfolio"]
    init_cap = float(p_cfg["initial_capital_usd"])
    risk_pct = float(p_cfg["risk_per_trade_pct"])
    max_pos_pct = float(p_cfg["max_position_pct"])
    max_open = int(p_cfg["max_open_positions"])
    max_heat_pct = float(p_cfg["max_portfolio_heat_pct"])
    max_mkt_pct = float(p_cfg["max_market_exposure_pct"])
    corr_win = int(p_cfg["correlation_window_days"])
    corr_thresh = float(p_cfg["correlation_warning_threshold"])
    max_corr_pos = int(p_cfg["max_correlated_positions"])

    selected_ids = [
        sid for sid, res in strategy_results.items() if res["classification"] == CLASS_ACCEPTED
    ]
    selection_note = "الاستراتيجيات المقبولة للمتابعة التجريبية فقط"
    if not selected_ids and include_needs_data_if_empty:
        selected_ids = [
            sid for sid, res in strategy_results.items() if res["classification"] == CLASS_NEEDS_DATA
        ]
        selection_note = "لا توجد استراتيجية مقبولة بالكامل؛ اختبار تجريبي لاستراتيجيات (تحتاج بيانات إضافية)"

    if not selected_ids:
        return {
            "included_strategies": [],
            "selection_note": "لم تتأهل أي استراتيجية للمحفظة المجمعة حسب المعايير المسبقة.",
            "wf_oos": None,
            "holdout_oos": None,
            "combined_oos": None,
            "rejected_by_constraints": {},
        }

    # Gather all candidate OOS trades from included strategies
    candidates: list[Trade] = []
    for sid in selected_ids:
        candidates.extend(oos_trades_map.get(sid, []))

    # Prioritize by entry_time ascending, then strategy WF expectancy descending
    strat_rank = {
        sid: float(strategy_results[sid]["wf_oos_metrics"]["expectancy_r"]) for sid in selected_ids
    }
    candidates.sort(key=lambda t: (t.entry_time, -strat_rank.get(t.strategy_id, 0.0)))

    ret_matrix = _build_return_matrix(data_by_market_tf)

    wf_start = pd.Timestamp(config["splits"]["wf_start"], tz="UTC")
    wf_end = pd.Timestamp(config["splits"]["wf_end"], tz="UTC")
    holdout_start = pd.Timestamp(config["splits"]["holdout_start"], tz="UTC")
    latest_ts = max((t.exit_time for t in candidates), default=holdout_start)

    equity = init_cap
    open_positions: list[dict[str, Any]] = []
    accepted_trades: list[Trade] = []
    rejected_counts = {
        "duplicate_symbol": 0,
        "max_open_positions": 0,
        "max_portfolio_heat": 0,
        "max_market_exposure": 0,
        "correlation_limit": 0,
        "insufficient_cash": 0,
    }
    equity_points: list[tuple[pd.Timestamp, float]] = [(wf_start, init_cap)]

    def _close_expired(cur_time: pd.Timestamp) -> None:
        nonlocal equity, open_positions
        still_open = []
        closing = [p for p in open_positions if p["trade"].exit_time <= cur_time]
        closing.sort(key=lambda p: p["trade"].exit_time)
        for p in closing:
            t: Trade = p["trade"]
            pnl = p["risk_usd"] * t.r_multiple
            equity += pnl
            equity_points.append((t.exit_time, equity))
        for p in open_positions:
            if p["trade"].exit_time > cur_time:
                still_open.append(p)
        open_positions = still_open

    for cand in candidates:
        _close_expired(cand.entry_time)

        # 1. Per-asset deduplication
        if any(p["trade"].symbol == cand.symbol for p in open_positions):
            rejected_counts["duplicate_symbol"] += 1
            continue

        # 2. Max concurrent open positions
        if len(open_positions) >= max_open:
            rejected_counts["max_open_positions"] += 1
            continue

        # 3. Portfolio open heat cap
        cur_heat = sum(p["risk_pct"] for p in open_positions)
        if cur_heat + risk_pct > max_heat_pct + 1e-9:
            rejected_counts["max_portfolio_heat"] += 1
            continue

        # 4. Position sizing under current equity
        risk_usd = equity * risk_pct
        stop_dist_pct = cand.risk_per_share / max(cand.entry_price, 1e-9)
        req_notional = min(risk_usd / max(stop_dist_pct, 1e-6), equity * max_pos_pct)
        used_notional = sum(p["notional_usd"] for p in open_positions)
        if used_notional + req_notional > equity * 0.98:
            rejected_counts["insufficient_cash"] += 1
            continue

        # 5. Single-market exposure cap
        mkt_notional = sum(p["notional_usd"] for p in open_positions if p["trade"].market == cand.market)
        if (mkt_notional + req_notional) > equity * max_mkt_pct:
            rejected_counts["max_market_exposure"] += 1
            continue

        # 6. Causal rolling correlation cluster limit (using strictly data BEFORE entry_time)
        if not ret_matrix.empty and cand.symbol in ret_matrix.columns and open_positions:
            hist_slice = ret_matrix.loc[: cand.entry_time - pd.Timedelta(days=1)].tail(corr_win)
            high_corr_count = 0
            if len(hist_slice) >= 25:
                c_ser = hist_slice[cand.symbol].dropna()
                for p in open_positions:
                    osym = p["trade"].symbol
                    if osym in hist_slice.columns:
                        pair = pd.concat([c_ser, hist_slice[osym]], axis=1).dropna()
                        if len(pair) >= 20:
                            corr_val = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
                            if not math.isnan(corr_val) and corr_val >= corr_thresh:
                                high_corr_count += 1
            if high_corr_count >= max_corr_pos:
                rejected_counts["correlation_limit"] += 1
                continue

        # Accept trade into combined portfolio
        eff_risk_usd = min(risk_usd, req_notional * stop_dist_pct)
        open_positions.append(
            {
                "trade": cand,
                "risk_usd": eff_risk_usd,
                "risk_pct": eff_risk_usd / max(equity, 1e-9),
                "notional_usd": req_notional,
            }
        )
        accepted_trades.append(cand)

    # Close remaining open positions at end
    _close_expired(latest_ts + pd.Timedelta(days=365))

    wf_acc = [t for t in accepted_trades if t.entry_time <= wf_end]
    ho_acc = [t for t in accepted_trades if t.entry_time >= holdout_start]

    wf_m = compute_strategy_metrics(wf_acc, wf_start, wf_end, init_cap, risk_pct)
    ho_m = compute_strategy_metrics(ho_acc, holdout_start, latest_ts, init_cap, risk_pct)
    comb_m = compute_strategy_metrics(accepted_trades, wf_start, latest_ts, init_cap, risk_pct)

    # Compact equity curve for UI visualization
    eq_curve = [{"date": ts.strftime("%Y-%m-%d"), "equity": round(val, 2)} for ts, val in equity_points]

    return {
        "included_strategies": selected_ids,
        "selection_note": selection_note,
        "candidate_signals_total": len(candidates),
        "executed_trades_total": len(accepted_trades),
        "rejected_by_constraints": rejected_counts,
        "wf_oos": wf_m,
        "holdout_oos": ho_m,
        "combined_oos": comb_m,
        "equity_curve": eq_curve,
    }
