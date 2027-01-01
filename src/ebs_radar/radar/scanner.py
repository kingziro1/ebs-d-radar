"""Unified 8-column EBS-D Radar scanner.

Guarantees:
- Only strategies classified as 'مقبولة للمتابعة التجريبية' (and NOT halted by kill-switch) emit active signals.
- Signals are computed strictly from the latest CLOSED candle; live spot price is displayed distinctly if available.
- One row per asset: multiple agreeing strategies are aggregated in one row without treating agreement as independent proof.
- Transparent ranking criterion based on OOS performance, liquidity, and risk/current exposure.
- Never outputs uncalibrated numeric confidence percentages or win probabilities.
- Emits concise warning flags ONLY for stale data, material events, or high correlation concentration.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.backtest.validation import CLASS_ACCEPTED, CLASS_NEEDS_DATA, CLASS_REJECTED
from ebs_radar.data.fetchers import fetch_live_crypto_prices, fetch_live_equity_prices
from ebs_radar.data.store import load_all_datasets, load_metadata
from ebs_radar.strategies.base import (
    STATUS_INVALIDATED,
    STATUS_NEAR,
    STATUS_TRIGGERED,
    STATUS_WATCH,
    RadarSignalSnapshot,
)
from ebs_radar.strategies.hypotheses import STRATEGY_BY_ID

STATUS_PRIORITY = {
    STATUS_TRIGGERED: 0,
    STATUS_NEAR: 1,
    STATUS_WATCH: 2,
    STATUS_INVALIDATED: 3,
}

MARKET_AR = {
    "crypto_spot": "كريبتو Spot",
    "us_equities": "أسهم أمريكية",
}


def _compute_pairwise_corr(
    sym_a: str,
    sym_b: str,
    data_1d: dict[str, pd.DataFrame],
    window: int = 60,
) -> float | None:
    if sym_a not in data_1d or sym_b not in data_1d or sym_a == sym_b:
        return None
    ra = data_1d[sym_a]["close"].pct_change().tail(window)
    rb = data_1d[sym_b]["close"].pct_change().tail(window)
    pair = pd.concat([ra, rb], axis=1).dropna()
    if len(pair) < 20:
        return None
    val = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
    return None if math.isnan(val) else val


def scan_radar(
    config: dict[str, Any],
    backtest_report: dict[str, Any],
    halted_strategies: set[str] | None = None,
    open_paper_symbols: set[str] | None = None,
    fetch_live: bool = True,
    timeframe_filter: str | None = None,
) -> dict[str, Any]:
    """Build the unified 8-column Arabic Radar table from closed candles + optional live prices."""
    halted = halted_strategies or set()
    open_syms = open_paper_symbols or set()
    meta = load_metadata()
    now_utc = dt.datetime.now(dt.timezone.utc)
    tf_filt = timeframe_filter.lower() if timeframe_filter else None

    # Build transparent per-timeframe status summary across all tested strategies
    tf_summary: dict[str, dict[str, int]] = {
        tf: {"accepted": 0, "needs_data": 0, "rejected": 0}
        for tf in ("1D", "4H", "1H", "15M")
    }
    approved_strats: list[tuple[str, dict[str, Any]]] = []
    for sid, sres in backtest_report.get("strategies", {}).items():
        tf_up = str(sres.get("timeframe", "1D")).upper()
        cls = sres.get("classification")
        if tf_up in tf_summary:
            if cls == CLASS_ACCEPTED:
                tf_summary[tf_up]["accepted"] += 1
            elif cls == CLASS_NEEDS_DATA:
                tf_summary[tf_up]["needs_data"] += 1
            elif cls == CLASS_REJECTED:
                tf_summary[tf_up]["rejected"] += 1
        if cls == CLASS_ACCEPTED and sid not in halted:
            if tf_filt is None or tf_up.lower() == tf_filt:
                approved_strats.append((sid, sres))

    # Load all cached datasets across 1D/4H/1H/15m
    data_map = load_all_datasets(config)
    all_1d: dict[str, pd.DataFrame] = {}
    all_1d.update(data_map.get(("crypto_spot", "1d"), {}))
    all_1d.update(data_map.get(("us_equities", "1d"), {}))

    # Evaluate every approved strategy across its market/timeframe universe
    snapshots_by_asset: dict[tuple[str, str], list[tuple[RadarSignalSnapshot, dict[str, Any]]]] = {}
    for sid, sres in approved_strats:
        strat = STRATEGY_BY_ID.get(sid)
        if not strat:
            continue
        mkt = strat.meta.market
        tf = strat.meta.timeframe.lower()
        dmap = data_map.get((mkt, tf), {})
        bench_sym = config["universe"][mkt]["benchmark"]
        bench_df = data_map.get((mkt, "1d"), {}).get(bench_sym)
        if bench_df is None or bench_df.empty:
            continue
        min_dv = float(config["universe"][mkt]["min_median_dollar_vol_20d"])
        min_hist = int(config["universe"][mkt]["min_history_bars_1d"])
        params = sres["locked_params"]

        for sym, df in dmap.items():
            snap = strat.evaluate_latest(sym, df, bench_df, params, min_dv, min_hist)
            if snap is not None:
                snapshots_by_asset.setdefault((mkt, sym), []).append((snap, sres))

    # Optional live spot prices (distinct from closed-candle signal price)
    live_prices: dict[str, dict[str, Any]] = {}
    if fetch_live and snapshots_by_asset:
        crypto_syms = [sym for (mkt, sym) in snapshots_by_asset if mkt == "crypto_spot"]
        eq_syms = [sym for (mkt, sym) in snapshots_by_asset if mkt == "us_equities"]
        if crypto_syms:
            live_prices.update(fetch_live_crypto_prices(crypto_syms))
        if eq_syms:
            live_prices.update(fetch_live_equity_prices(eq_syms))

    # Build one consolidated row per asset
    rows: list[dict[str, Any]] = []
    corr_win = int(config["portfolio"]["correlation_window_days"])
    corr_thresh = float(config["portfolio"]["correlation_warning_threshold"])

    stale_any = False
    event_symbols: list[str] = []

    for (mkt, sym), items in snapshots_by_asset.items():
        # Order strategies for this asset by status priority, then combined OOS expectancy
        items.sort(
            key=lambda x: (
                STATUS_PRIORITY.get(x[0].status, 9),
                -float(x[1]["combined_oos_metrics"]["expectancy_r"]),
            )
        )
        primary_snap, primary_sres = items[0]
        agreeing = [x for x in items if x[0].status == primary_snap.status]

        if len(agreeing) > 1:
            strat_label = " + ".join(x[0].strategy_name_ar for x in agreeing)
            multi_agree = True
        else:
            strat_label = primary_snap.strategy_name_ar
            multi_agree = False

        # Audit metadata for freshness & liquidity
        audit_key = f"{mkt}:{primary_snap.timeframe.lower()}:{sym}"
        audit_info = meta.get("audit", {}).get(audit_key, {})
        df_sym = data_map[(mkt, primary_snap.timeframe.lower())].get(sym)

        # Freshness check
        if mkt == "crypto_spot":
            stale_h = float(
                config["freshness"]["crypto_stale_hours"]
                if primary_snap.timeframe.lower() == "1d"
                else config["freshness"].get("crypto_intraday_stale_hours", 8)
            )
        else:
            stale_h = float(config["freshness"]["equities_stale_hours"])
        bar_close_dt = pd.Timestamp(primary_snap.closed_bar_time_utc)
        if bar_close_dt.tzinfo is None:
            bar_close_dt = bar_close_dt.tz_localize("UTC")
        age_hours = (now_utc - bar_close_dt.to_pydatetime()).total_seconds() / 3600.0
        is_stale = age_hours > stale_h
        if is_stale:
            stale_any = True

        # Material event check (extreme shock bar > 3.2x ATR or recent corporate split/dividend ex-date)
        material_event_note = None
        if df_sym is not None and len(df_sym) >= 20:
            last_bar = df_sym.iloc[-1]
            bar_range = float(last_bar["high"] - last_bar["low"])
            if primary_snap.atr_value > 0 and bar_range > 3.2 * primary_snap.atr_value:
                material_event_note = f"تذبذب استثنائي في آخر شمعة ({bar_range/primary_snap.atr_value:.1f}x ATR)"
            elif mkt == "us_equities" and (
                float(df_sym["split_ratio"].tail(3).ne(1.0).any())
                or float(df_sym["dividend"].tail(2).gt(0).any())
            ):
                material_event_note = "توزيع نقدي أو تجزئة سهم خلال آخر جلستين"
        if material_event_note and primary_snap.status in (STATUS_TRIGGERED, STATUS_NEAR):
            event_symbols.append(sym)

        # Liquidity & Risk & Exposure components for transparent ranking (NOT a confidence %)
        med_dv = float(audit_info.get("median_dollar_vol_20d", 0.0))
        min_dv = float(config["universe"][mkt]["min_median_dollar_vol_20d"])
        oos_exp = float(primary_sres["combined_oos_metrics"]["expectancy_r"])
        oos_pf = float(primary_sres["combined_oos_metrics"]["profit_factor"])
        atr_pct = (primary_snap.atr_value / max(primary_snap.closed_price, 1e-9)) * 100.0

        # Correlation with open paper positions
        max_corr_open = 0.0
        corr_with_sym = None
        for osym in open_syms:
            c = _compute_pairwise_corr(sym, osym, all_1d, corr_win)
            if c is not None and c > max_corr_open:
                max_corr_open = c
                corr_with_sym = osym

        # Transparent normalized ranking score (0..100 scale purely for ordering, explicitly documented)
        oos_component = min(max((oos_exp / 0.35) * 60.0 + (oos_pf - 1.0) * 40.0, 0.0), 100.0)
        liq_ratio = max(med_dv / max(min_dv, 1.0), 1.0)
        liq_component = min(math.log10(liq_ratio + 1.0) * 45.0, 100.0)
        vol_penalty = min(atr_pct * 6.0, 50.0)
        corr_penalty = 35.0 if max_corr_open >= corr_thresh else (15.0 if sym in open_syms else 0.0)
        risk_fit_component = max(100.0 - vol_penalty - corr_penalty, 0.0)

        rank_score = round(0.45 * oos_component + 0.25 * liq_component + 0.30 * risk_fit_component, 1)

        live_info = live_prices.get(sym)
        live_px = live_info["price"] if live_info else None
        live_diff_pct = (
            round(((live_px - primary_snap.closed_price) / primary_snap.closed_price) * 100.0, 2)
            if live_px is not None and primary_snap.closed_price > 0
            else None
        )

        # Row-level concise warning only if genuinely triggered
        row_warnings: list[str] = []
        if is_stale:
            row_warnings.append("بيانات قديمة")
        if material_event_note:
            row_warnings.append("حدث مؤثر")
        if max_corr_open >= corr_thresh:
            row_warnings.append(f"تركز ارتباط مرتفع مع {corr_with_sym} ({max_corr_open:.2f})")
        # Real Binance order-flow exhaustion warning (verified by A/B ablation)
        if mkt == "crypto_spot" and df_sym is not None and "taker_buy_ratio" in df_sym.columns and len(df_sym) > 0:
            tb_last = float(df_sym["taker_buy_ratio"].iloc[-1])
            if not math.isnan(tb_last) and tb_last < 0.48 and primary_snap.status in (STATUS_TRIGGERED, STATUS_NEAR):
                row_warnings.append(f"استنزاف بيعي (شراء فوري {tb_last*100:.0f}%)")

        rows.append(
            {
                # Exact 8 table columns
                "symbol": sym,
                "market_timeframe": f"{MARKET_AR[mkt]} / {primary_snap.timeframe}",
                "strategy": strat_label,
                "status": primary_snap.status,
                "trigger_zone": primary_snap.trigger_zone,
                "invalidation": primary_snap.invalidation_text,
                "target_rr": primary_snap.target_rr_text,
                "short_reason": primary_snap.short_reason,
                # Structured metadata for detail drawer & ranking (hidden from main 8 columns)
                "market": mkt,
                "timeframe": primary_snap.timeframe,
                "primary_strategy_id": primary_snap.strategy_id,
                "agreeing_strategy_ids": [x[0].strategy_id for x in agreeing],
                "multi_strategy_agreement": multi_agree,
                "agreement_note": (
                    "تنبيه منهجي: اتفاق أكثر من استراتيجية على الأصل لا يُحتسب دليلًا مستقلًا تلقائيًا."
                    if multi_agree
                    else None
                ),
                "closed_price": round(primary_snap.closed_price, 4),
                "closed_bar_time_utc": primary_snap.closed_bar_time_utc,
                "live_price": round(live_px, 4) if live_px is not None else None,
                "live_price_time_utc": live_info["timestamp_utc"] if live_info else None,
                "live_diff_pct": live_diff_pct,
                "invalidation_level": primary_snap.invalidation_level,
                "atr_value": round(primary_snap.atr_value, 4),
                "atr_pct": round(atr_pct, 2),
                "median_dollar_vol_20d": round(med_dv, 2),
                "rank_score": rank_score,
                "rank_breakdown": {
                    "oos_performance_weight_45": round(oos_component, 1),
                    "liquidity_weight_25": round(liq_component, 1),
                    "risk_and_exposure_weight_30": round(risk_fit_component, 1),
                },
                "oos_summary": {
                    "expectancy_r": primary_sres["combined_oos_metrics"]["expectancy_r"],
                    "profit_factor": primary_sres["combined_oos_metrics"]["profit_factor"],
                    "trades_count": primary_sres["combined_oos_metrics"]["trades_count"],
                    "max_drawdown": primary_sres["combined_oos_metrics"]["max_drawdown"],
                    "statistical_tier": primary_sres.get("statistical_tier", primary_sres["classification"]),
                    "dsr_prob": primary_sres.get("deflated_sharpe_prob"),
                    "luck_bar_annualized": (primary_sres.get("dsr_diagnostics") or {}).get("luck_bar_annualized"),
                    "sr_annualized": (primary_sres.get("dsr_diagnostics") or {}).get("sr_annualized"),
                },
                "warnings": row_warnings,
                "material_event_note": material_event_note,
                "all_strategies_detail": [
                    {
                        "strategy_id": x[0].strategy_id,
                        "name_ar": x[0].strategy_name_ar,
                        "status": x[0].status,
                        "trigger_zone": x[0].trigger_zone,
                        "invalidation": x[0].invalidation_text,
                        "target_rr": x[0].target_rr_text,
                        "short_reason": x[0].short_reason,
                        "details": x[0].details,
                    }
                    for x in items
                ],
            }
        )

    # Check high correlation concentration among active (triggered + near) signals
    active_syms = [r["symbol"] for r in rows if r["status"] in (STATUS_TRIGGERED, STATUS_NEAR)]
    high_corr_pairs: list[str] = []
    for i in range(len(active_syms)):
        for j in range(i + 1, len(active_syms)):
            c = _compute_pairwise_corr(active_syms[i], active_syms[j], all_1d, corr_win)
            if c is not None and c >= corr_thresh:
                high_corr_pairs.append(f"{active_syms[i]}↔{active_syms[j]} ({c:.2f})")

    # Global concise warnings ONLY when triggered
    global_warnings: list[str] = []
    if stale_any:
        global_warnings.append("بيانات قديمة: بعض الأصول لم تُحدّث ضمن النافذة الزمنية المعتمدة.")
    if event_symbols:
        global_warnings.append(f"حدث مؤثر: تقلب استثنائي أو استحقاق توزيع/تجزئة على {', '.join(event_symbols[:4])}.")
    if high_corr_pairs:
        global_warnings.append(f"تركز ارتباط مرتفع بين فرص نشطة: {', '.join(high_corr_pairs[:3])}.")

    # Sort rows transparently: Status Priority -> Rank Score Descending
    rows.sort(key=lambda r: (STATUS_PRIORITY.get(r["status"], 9), -r["rank_score"]))

    return {
        "generated_at_utc": now_utc.isoformat(),
        "data_updated_at_utc": meta.get("updated_at_utc"),
        "active_approved_strategies": [
            {"strategy_id": sid, "name_ar": sres["name_ar"], "market": sres["market"], "timeframe": sres["timeframe"]}
            for sid, sres in approved_strats
        ],
        "timeframe_summary": tf_summary,
        "timeframe_filter": tf_filt or "all",
        "halted_strategies": sorted(list(halted)),
        "ranking_methodology_ar": "الترتيب الشفاف: أولوية الحالة (تحقق الشرط ← اقترب ← مراقبة ← أُبطلت) ثم معيار مركّب من الأداء خارج العينة (45%) والسيولة (25%) وملاءمة المخاطرة والارتباط الحالي (30%). لا تُعرض أي نسبة ثقة غير معايرة.",
        "warnings": global_warnings,
        "counts": {
            "total_assets": len(rows),
            "triggered": sum(1 for r in rows if r["status"] == STATUS_TRIGGERED),
            "near": sum(1 for r in rows if r["status"] == STATUS_NEAR),
            "watch": sum(1 for r in rows if r["status"] == STATUS_WATCH),
            "invalidated": sum(1 for r in rows if r["status"] == STATUS_INVALIDATED),
        },
        "rows": rows,
    }
