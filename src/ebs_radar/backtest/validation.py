"""Multi-timeframe Walk-Forward validation with embargo, untouched Final Holdout, cumulative trial ledger, DSR Luck Bar, and two-tier certainty classification."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.backtest.engine import Trade, simulate_symbol_trades
from ebs_radar.backtest.metrics import (
    benjamini_hochberg,
    classify_market_regimes,
    compute_buy_and_hold_baseline,
    compute_simple_ma_baseline,
    compute_strategy_metrics,
    deflated_sharpe_diagnostics,
)
from ebs_radar.config import REPORTS_DIR, ensure_dirs, get_side_cost_bps, get_split_spec
from ebs_radar.strategies.base import BaseStrategy
from ebs_radar.strategies.hypotheses import ALL_STRATEGIES

CLASS_ACCEPTED = "مقبولة للمتابعة التجريبية"
CLASS_NEEDS_DATA = "تحتاج بيانات إضافية"
CLASS_REJECTED = "مرفوضة"

TIER_STAT_CERTIFIED = "معتمدة إحصائيًا (DSR ≥ 0.95)"
TIER_PAPER_ONLY = "متابعة تجريبية فقط (Paper Only — DSR < 0.95)"

CUMULATIVE_TRIALS_PATH = REPORTS_DIR / "cumulative_trials.jsonl"


def _load_cumulative_trials(path: Path = CUMULATIVE_TRIALS_PATH) -> dict[str, dict[str, Any]]:
    """Load append-only historical registry of every unique trial ever tested."""
    seen: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return seen
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            sig = rec.get("trial_signature")
            if sig:
                seen[sig] = rec
        except Exception:
            continue
    return seen


def _append_cumulative_trials(
    new_records: list[dict[str, Any]], path: Path = CUMULATIVE_TRIALS_PATH
) -> dict[str, dict[str, Any]]:
    """Append newly observed trials without ever deleting prior historical tries."""
    ensure_dirs()
    existing = _load_cumulative_trials(path)
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    to_write = []
    for rec in new_records:
        sig = rec["trial_signature"]
        if sig not in existing:
            entry = dict(rec)
            entry["first_logged_utc"] = now_iso
            existing[sig] = entry
            to_write.append(entry)
    if to_write:
        with path.open("a", encoding="utf-8") as f:
            for item in to_write:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return existing


def _build_wf_folds(
    wf_start: pd.Timestamp, wf_end: pd.Timestamp, n_folds: int
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Partition [wf_start, wf_end] into `n_folds` contiguous chronological OOS blocks."""
    total_sec = (wf_end - wf_start).total_seconds()
    step = total_sec / max(n_folds, 1)
    folds: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for k in range(n_folds):
        s = wf_start + pd.Timedelta(seconds=k * step)
        e = wf_end if k == n_folds - 1 else (wf_start + pd.Timedelta(seconds=(k + 1) * step) - pd.Timedelta(seconds=1))
        folds.append((s, e))
    return folds


def _run_universe(
    strategy: BaseStrategy,
    datasets: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame,
    params: dict[str, Any],
    side_cost_bps: float,
    min_dollar_vol: float,
    min_history_bars: int,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    risk_budget_usd: float,
    max_notional_usd: float,
    regime_series: pd.Series,
    signal_cache: dict[tuple[str, str], pd.DataFrame] | None = None,
) -> tuple[list[Trade], float]:
    """Simulate a strategy across all symbols in a market/timeframe over [start_ts, end_ts]."""
    all_trades: list[Trade] = []
    any_active_dates: set[pd.Timestamp] = set()
    p_key = json.dumps(params, sort_keys=True)

    for sym, df in datasets.items():
        if len(df) < 120:
            continue
        ck = (sym, p_key)
        if signal_cache is not None and ck in signal_cache:
            sig = signal_cache[ck]
        else:
            sig = strategy.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
            if signal_cache is not None:
                signal_cache[ck] = sig

        trades, active_mask = simulate_symbol_trades(
            symbol=sym,
            market=strategy.meta.market,
            timeframe=strategy.meta.timeframe,
            strategy_id=strategy.meta.strategy_id,
            df=df,
            signals=sig,
            side_cost_bps=side_cost_bps,
            start_ts=start_ts,
            end_ts=end_ts,
            risk_budget_usd=risk_budget_usd,
            max_notional_usd=max_notional_usd,
            regime_series=regime_series,
        )
        all_trades.extend(trades)
        sub_active = active_mask[(active_mask.index >= start_ts) & (active_mask.index <= end_ts)]
        if len(sub_active) and sub_active.any():
            any_active_dates.update(sub_active.index[sub_active.to_numpy()].normalize().unique())

    total_days = max((end_ts - start_ts).days, 1)
    exposure_pct = min(100.0, (len(any_active_dates) / total_days) * 100.0)
    return all_trades, exposure_pct


def _score_is_metrics(m: dict[str, Any]) -> float:
    """Regularized in-sample selection score favoring positive expectancy, sample size, and low DD."""
    if m["trades_count"] < 10:
        return -999.0
    exp_r = m["expectancy_r"]
    pf_bonus = min(max(m["profit_factor"] - 1.0, -0.5), 1.5) * 0.08
    dd_pen = (m["max_drawdown"] / 100.0) * 0.5
    return exp_r + pf_bonus - dd_pen


def _per_trade_sr(trades: list[Trade]) -> float:
    if len(trades) < 5:
        return 0.0
    arr = np.array([t.r_multiple for t in trades], dtype=float)
    sd = float(arr.std(ddof=1))
    return float(arr.mean() / sd) if sd > 1e-12 else 0.0


def evaluate_all_strategies(
    config: dict[str, Any],
    data_by_market_tf: dict[tuple[str, str], dict[str, pd.DataFrame]],
) -> dict[str, Any]:
    """Execute full multi-timeframe chronological IS -> Walk-Forward (with embargo) -> untouched Final Holdout study."""
    ensure_dirs()
    splits = config["splits"]
    p_cfg = config["portfolio"]
    acc_cfg = config["acceptance"]

    init_cap = float(p_cfg["initial_capital_usd"])
    risk_pct = float(p_cfg["risk_per_trade_pct"])
    risk_usd = init_cap * risk_pct
    max_notional = init_cap * float(p_cfg["max_position_pct"])
    min_oos_days = int(acc_cfg.get("min_oos_calendar_days", 180))
    dsr_cert_bar = float(acc_cfg.get("dsr_certified_threshold", 0.95))
    bh_cert_bar = float(acc_cfg.get("bh_fdr_certified_threshold", 0.05))

    latest_end_by_mt: dict[tuple[str, str], pd.Timestamp] = {}
    for (mkt, tf), dmap in data_by_market_tf.items():
        if dmap:
            latest_end_by_mt[(mkt, tf)] = max(df.index[-1] for df in dmap.values())

    # Baselines aligned to each market's 1D split window
    baselines: dict[str, Any] = {}
    for mkt in ("crypto_spot", "us_equities"):
        sp1 = get_split_spec(config, mkt, "1d")
        d_s = pd.Timestamp(sp1["dev_start"], tz="UTC")
        d_e = pd.Timestamp(sp1["dev_end"], tz="UTC")
        w_s = pd.Timestamp(sp1["wf_start"], tz="UTC")
        w_e = pd.Timestamp(sp1["wf_end"], tz="UTC")
        h_s = pd.Timestamp(sp1["holdout_start"], tz="UTC")
        h_e = latest_end_by_mt[(mkt, "1d")]
        bench_sym = config["universe"][mkt]["benchmark"]
        bench_df = data_by_market_tf[(mkt, "1d")][bench_sym]
        cost_bps = get_side_cost_bps(config, mkt, 1.0, timeframe="1d")
        ma_n = 100 if mkt == "crypto_spot" else 200
        baselines[mkt] = {
            "benchmark_symbol": bench_sym,
            "wf_window": f"{sp1['wf_start']} → {sp1['wf_end']}",
            "holdout_window": f"{sp1['holdout_start']} → {h_e.strftime('%Y-%m-%d')}",
            "dev": {
                "buy_and_hold": compute_buy_and_hold_baseline(bench_df, d_s, d_e, cost_bps),
                f"simple_sma{ma_n}": compute_simple_ma_baseline(bench_df, d_s, d_e, ma_n, cost_bps),
            },
            "wf_oos": {
                "buy_and_hold": compute_buy_and_hold_baseline(bench_df, w_s, w_e, cost_bps),
                f"simple_sma{ma_n}": compute_simple_ma_baseline(bench_df, w_s, w_e, ma_n, cost_bps),
            },
            "holdout_oos": {
                "buy_and_hold": compute_buy_and_hold_baseline(bench_df, h_s, h_e, cost_bps),
                f"simple_sma{ma_n}": compute_simple_ma_baseline(bench_df, h_s, h_e, ma_n, cost_bps),
            },
        }

    experiment_log: list[dict[str, Any]] = []
    cumulative_new_entries: list[dict[str, Any]] = []
    strategy_results: dict[str, Any] = {}
    strategy_oos_trades_for_portfolio: dict[str, list[Trade]] = {}
    strategy_oos_meta_for_dsr: dict[str, dict[str, Any]] = {}

    for strat in ALL_STRATEGIES:
        mkt = strat.meta.market
        tf = strat.meta.timeframe.lower()
        datasets = data_by_market_tf.get((mkt, tf), {})
        if not datasets:
            continue

        sp = get_split_spec(config, mkt, tf)
        dev_start = pd.Timestamp(sp["dev_start"], tz="UTC")
        dev_end = pd.Timestamp(sp["dev_end"], tz="UTC")
        wf_start = pd.Timestamp(sp["wf_start"], tz="UTC")
        wf_end = pd.Timestamp(sp["wf_end"], tz="UTC")
        holdout_start = pd.Timestamp(sp["holdout_start"], tz="UTC")
        h_end = latest_end_by_mt[(mkt, tf)]
        embargo_days = int(sp["embargo_days"])
        wf_folds = _build_wf_folds(wf_start, wf_end, int(sp["wf_folds"]))

        bench_sym = config["universe"][mkt]["benchmark"]
        bench_df = data_by_market_tf[(mkt, "1d")][bench_sym]
        regime_series_1d = classify_market_regimes(bench_df)
        if tf != "1d":
            all_idx = sorted(set().union(*(df.index for df in datasets.values())))
            regime_series = regime_series_1d.reindex(pd.DatetimeIndex(all_idx), method="ffill").fillna("تذبذب")
        else:
            regime_series = regime_series_1d

        min_dv = float(config["universe"][mkt]["min_median_dollar_vol_20d"])
        min_hist = int(config["universe"][mkt]["min_history_bars_1d"])
        base_cost = get_side_cost_bps(config, mkt, 1.0, timeframe=tf)

        combos = strat.meta.iter_param_combos()
        sig_cache: dict[tuple[str, str], pd.DataFrame] = {}

        # 1. Log ALL pre-registered parameter combinations on Development (IS)
        dev_grid_records = []
        for idx_c, params in enumerate(combos):
            tr_dev, exp_dev = _run_universe(
                strat, datasets, bench_df, params, base_cost, min_dv, min_hist,
                dev_start, dev_end, risk_usd, max_notional, regime_series, sig_cache
            )
            m_dev = compute_strategy_metrics(tr_dev, dev_start, dev_end, init_cap, risk_pct, exp_dev)
            sr_pt = _per_trade_sr(tr_dev)
            sig_str = f"{strat.meta.strategy_id}|{json.dumps(params, sort_keys=True)}|{sp['dev_start']}_{sp['dev_end']}"
            rec = {
                "trial_id": f"{strat.meta.strategy_id}_T{idx_c+1}",
                "trial_signature": sig_str,
                "strategy_id": strat.meta.strategy_id,
                "market": mkt,
                "timeframe": tf,
                "params": params,
                "dev_sr_per_trade": round(sr_pt, 4),
                "dev_metrics": m_dev,
                "dev_score": round(_score_is_metrics(m_dev), 4),
            }
            dev_grid_records.append(rec)
            experiment_log.append(rec)
            cumulative_new_entries.append(
                {
                    "trial_signature": sig_str,
                    "strategy_id": strat.meta.strategy_id,
                    "market": mkt,
                    "timeframe": tf,
                    "params": params,
                    "dev_window": f"{sp['dev_start']}..{sp['dev_end']}",
                    "dev_sr_per_trade": round(sr_pt, 4),
                    "dev_trades": m_dev["trades_count"],
                    "dev_expectancy_r": m_dev["expectancy_r"],
                }
            )

        neighbor_positive_ratio = (
            sum(1 for r in dev_grid_records if r["dev_metrics"]["expectancy_r"] > 0) / max(len(dev_grid_records), 1)
        )

        # 2. Expanding Walk-Forward Validation with embargo gap
        wf_trades_all: list[Trade] = []
        wf_fold_details = []
        for f_idx, (f_start, f_end) in enumerate(wf_folds):
            train_end = f_start - pd.Timedelta(days=embargo_days)
            best_score = -1e9
            best_params = combos[0]
            for params in combos:
                tr_tr, exp_tr = _run_universe(
                    strat, datasets, bench_df, params, base_cost, min_dv, min_hist,
                    dev_start, train_end, risk_usd, max_notional, regime_series, sig_cache
                )
                m_tr = compute_strategy_metrics(tr_tr, dev_start, train_end, init_cap, risk_pct, exp_tr)
                sc = _score_is_metrics(m_tr)
                if sc > best_score:
                    best_score = sc
                    best_params = params

            tr_fold, exp_fold = _run_universe(
                strat, datasets, bench_df, best_params, base_cost, min_dv, min_hist,
                f_start, f_end, risk_usd, max_notional, regime_series, sig_cache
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

        # Lock ONE final parameter set strictly from pre-Holdout data (never touching Holdout!)
        pre_holdout_end = holdout_start - pd.Timedelta(days=embargo_days)
        best_pre_score = -1e9
        locked_params = combos[0]
        locked_dev_metrics = dev_grid_records[0]["dev_metrics"]
        for rec in dev_grid_records:
            params = rec["params"]
            tr_pre, exp_pre = _run_universe(
                strat, datasets, bench_df, params, base_cost, min_dv, min_hist,
                dev_start, pre_holdout_end, risk_usd, max_notional, regime_series, sig_cache
            )
            m_pre = compute_strategy_metrics(tr_pre, dev_start, pre_holdout_end, init_cap, risk_pct, exp_pre)
            sc = _score_is_metrics(m_pre)
            if sc > best_pre_score:
                best_pre_score = sc
                locked_params = params
                locked_dev_metrics = rec["dev_metrics"]

        # 3. Single untouched Final Holdout evaluation
        holdout_trades, holdout_exp = _run_universe(
            strat, datasets, bench_df, locked_params, base_cost, min_dv, min_hist,
            holdout_start, h_end, risk_usd, max_notional, regime_series, sig_cache
        )
        holdout_metrics = compute_strategy_metrics(holdout_trades, holdout_start, h_end, init_cap, risk_pct, holdout_exp)

        combined_oos_trades = wf_trades_all + holdout_trades
        combined_oos_metrics = compute_strategy_metrics(combined_oos_trades, wf_start, h_end, init_cap, risk_pct)
        oos_calendar_days = max((h_end - wf_start).days, 1)
        oos_years = max(oos_calendar_days / 365.25, 0.1)

        # 4. Cost Sensitivity Stress Test on Combined OOS (1.0x, 1.5x, 2.0x)
        cost_stress = {}
        for mult in (1.0, 1.5, 2.0):
            c_bps = get_side_cost_bps(config, mkt, mult, timeframe=tf)
            tr_wf_c, _ = _run_universe(
                strat, datasets, bench_df, locked_params, c_bps, min_dv, min_hist,
                wf_start, wf_end, risk_usd, max_notional, regime_series, sig_cache
            )
            tr_ho_c, _ = _run_universe(
                strat, datasets, bench_df, locked_params, c_bps, min_dv, min_hist,
                holdout_start, h_end, risk_usd, max_notional, regime_series, sig_cache
            )
            m_c = compute_strategy_metrics(tr_wf_c + tr_ho_c, wf_start, h_end, init_cap, risk_pct)
            cost_stress[f"{mult:.1f}x"] = {
                "side_cost_bps": round(c_bps, 1),
                "round_trip_bps": round(c_bps * 2.0, 1),
                "trades_count": m_c["trades_count"],
                "expectancy_r": m_c["expectancy_r"],
                "profit_factor": m_c["profit_factor"],
                "total_return": m_c["total_return"],
                "max_drawdown": m_c["max_drawdown"],
            }

        # 5. Survivorship bias check for US Equities: ETF-only subset OOS performance
        etf_subset_oos = None
        if mkt == "us_equities":
            etf_set = set(config["universe"]["us_equities"]["etfs"])
            etf_trades = [t for t in combined_oos_trades if t.symbol in etf_set]
            etf_subset_oos = compute_strategy_metrics(etf_trades, wf_start, h_end, init_cap, risk_pct)

        # 6. Pre-Registered Operational Classification (before DSR tier split)
        max_dd_limit = (
            float(acc_cfg["max_oos_drawdown_crypto"]) * 100.0
            if mkt == "crypto_spot"
            else float(acc_cfg["max_oos_drawdown_equities"]) * 100.0
        )
        reasons_ar = []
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

        if not passes_coverage:
            reasons_ar.append(
                f"تغطية بيانات خارج العينة غير كافية ({oos_calendar_days} يومًا فقط < {min_oos_days} يومًا المطلوب لاختبار أنظمة سوق متعددة)"
            )
        if not passes_sample:
            reasons_ar.append(
                f"حجم العينة خارج العينة غير كافٍ ({combined_oos_metrics['trades_count']} إجمالي / {holdout_metrics['trades_count']} في Holdout)"
            )
        if not passes_wf:
            reasons_ar.append(f"توقع Walk-Forward ({wf_metrics['expectancy_r']:+.3f}R) دون الحد (+{acc_cfg['min_wf_expectancy_r']}R)")
        if not passes_ho:
            reasons_ar.append(f"توقع الاختبار النهائي Holdout ({holdout_metrics['expectancy_r']:+.3f}R) غير موجب")
        if not passes_pf:
            reasons_ar.append(f"Profit Factor خارج العينة ({combined_oos_metrics['profit_factor']:.2f}) دون {acc_cfg['min_oos_profit_factor']}")
        if not passes_dd:
            reasons_ar.append(f"أقصى انخفاض ({combined_oos_metrics['max_drawdown']:.1f}%) تجاوز السقف ({max_dd_limit:.0f}%)")
        if not passes_cost15:
            reasons_ar.append(f"التوقع يصبح غير موجب تحت 1.5x تكاليف ({cost_stress['1.5x']['expectancy_r']:+.3f}R)")
        if not passes_neighbors:
            reasons_ar.append(f"ثبات المعلمات ضعيف ({neighbor_positive_ratio*100:.0f}% موجبة فقط)")

        if all([passes_coverage, passes_sample, passes_wf, passes_ho, passes_pf, passes_dd, passes_cost15, passes_neighbors]):
            classification = CLASS_ACCEPTED
            reasons_ar.append("اجتازت جميع معايير القبول المسبقة خارج العينة وحساسية التكاليف وثبات المعلمات وتغطية البيانات.")
        elif (
            combined_oos_metrics["expectancy_r"] > 0.0
            and combined_oos_metrics["profit_factor"] >= 1.05
            and holdout_metrics["expectancy_r"] >= -0.05
            and passes_dd
        ):
            classification = CLASS_NEEDS_DATA
        else:
            classification = CLASS_REJECTED

        strategy_results[strat.meta.strategy_id] = {
            "strategy_id": strat.meta.strategy_id,
            "name_ar": strat.meta.name_ar,
            "name_en": strat.meta.name_en,
            "market": mkt,
            "timeframe": tf.upper(),
            "paradigm": strat.meta.paradigm,
            "rationale_ar": strat.meta.rationale_ar,
            "rules_ar": strat.meta.rules_ar,
            "risk_rules_ar": strat.meta.risk_rules_ar,
            "regimes_ar": strat.meta.regimes_ar,
            "split_window": {
                "dev": f"{sp['dev_start']} → {sp['dev_end']}",
                "wf_oos": f"{sp['wf_start']} → {sp['wf_end']} ({sp['wf_folds']} folds, embargo {embargo_days}d)",
                "holdout_oos": f"{sp['holdout_start']} → {h_end.strftime('%Y-%m-%d')}",
                "oos_calendar_days": oos_calendar_days,
                "side_cost_bps": base_cost,
            },
            "locked_params": locked_params,
            "trials_tested": len(combos),
            "neighbor_positive_ratio": round(neighbor_positive_ratio * 100.0, 1),
            "dev_metrics": locked_dev_metrics,
            "wf_oos_metrics": wf_metrics,
            "wf_folds": wf_fold_details,
            "holdout_oos_metrics": holdout_metrics,
            "combined_oos_metrics": combined_oos_metrics,
            "cost_stress": cost_stress,
            "etf_subset_oos": etf_subset_oos,
            "classification": classification,
            "classification_reasons": reasons_ar,
        }
        strategy_oos_trades_for_portfolio[strat.meta.strategy_id] = combined_oos_trades
        strategy_oos_meta_for_dsr[strat.meta.strategy_id] = {
            "trades": combined_oos_trades,
            "trades_per_year": len(combined_oos_trades) / oos_years,
        }

    # Persist append-only cumulative trial ledger & compute empirical cross-trial SR std
    all_cum_trials = _append_cumulative_trials(cumulative_new_entries)
    n_cumulative_trials = max(len(all_cum_trials), len(experiment_log), 1)
    cum_srs = [float(v["dev_sr_per_trade"]) for v in all_cum_trials.values() if v.get("dev_trades", 0) >= 10]
    empirical_trial_sr_std = float(np.std(cum_srs, ddof=1)) if len(cum_srs) >= 5 else 0.08
    bonferroni_alpha = round(0.05 / n_cumulative_trials, 6)

    # Multiple testing Benjamini-Hochberg across all strategies' Combined OOS p-values
    s_ids = list(strategy_results.keys())
    raw_p = [strategy_results[sid]["combined_oos_metrics"]["p_value_r"] for sid in s_ids]
    bh_q = benjamini_hochberg(raw_p)

    for sid, qv in zip(s_ids, bh_q):
        sres = strategy_results[sid]
        meta_dsr = strategy_oos_meta_for_dsr[sid]
        oos_r_arr = np.array([t.r_multiple * risk_pct for t in meta_dsr["trades"]], dtype=float)
        dsr_diag = deflated_sharpe_diagnostics(
            oos_r_arr,
            n_trials=n_cumulative_trials,
            trial_sr_std=empirical_trial_sr_std,
            trades_per_year=meta_dsr["trades_per_year"],
        )
        p_raw = float(sres["combined_oos_metrics"]["p_value_r"])
        passes_bonf = bool(p_raw < bonferroni_alpha)
        sres["bh_fdr_q_value"] = qv
        sres["bonferroni_alpha"] = bonferroni_alpha
        sres["passes_bonferroni"] = passes_bonf
        sres["deflated_sharpe_prob"] = dsr_diag["dsr_prob"]
        sres["dsr_diagnostics"] = dsr_diag

        # Two-tier statistical certainty badge (strictly separates DSR >= 0.95 & BH-q < 0.05 from Paper-Only)
        if sres["classification"] == CLASS_ACCEPTED:
            if dsr_diag["dsr_prob"] >= dsr_cert_bar and qv < bh_cert_bar:
                sres["statistical_tier"] = TIER_STAT_CERTIFIED
            else:
                sres["statistical_tier"] = TIER_PAPER_ONLY
        else:
            sres["statistical_tier"] = sres["classification"]

    # BH q-values across ALL logged experiments on Dev
    all_dev_p = [e["dev_metrics"]["p_value_r"] for e in experiment_log]
    all_dev_q = benjamini_hochberg(all_dev_p)
    for e, qv in zip(experiment_log, all_dev_q):
        e["dev_bh_fdr_q"] = qv

    (REPORTS_DIR / "experiment_log.json").write_text(
        json.dumps(
            {
                "current_run_trials": len(experiment_log),
                "cumulative_trials_all_time": n_cumulative_trials,
                "empirical_trial_sr_std": round(empirical_trial_sr_std, 4),
                "bonferroni_alpha_005": bonferroni_alpha,
                "significant_raw_p_005": sum(1 for e in experiment_log if e["dev_metrics"]["p_value_r"] < 0.05),
                "significant_bh_fdr_005": sum(1 for e in experiment_log if e["dev_bh_fdr_q"] < 0.05),
                "experiments": experiment_log,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    eq_sp = get_split_spec(config, "us_equities", "1d")
    cr_sp = get_split_spec(config, "crypto_spot", "1d")
    return {
        "splits": {
            "dev": f"أسهم {eq_sp['dev_start']}→{eq_sp['dev_end']} | كريبتو {cr_sp['dev_start']}→{cr_sp['dev_end']}",
            "wf_oos": f"أسهم {eq_sp['wf_start']}→{eq_sp['wf_end']} ({eq_sp['wf_folds']} folds) | كريبتو {cr_sp['wf_start']}→{cr_sp['wf_end']} ({cr_sp['wf_folds']} folds)",
            "holdout_oos": f"{splits['holdout_start']} → {latest_end_by_mt[('crypto_spot', '1d')].strftime('%Y-%m-%d')}",
            "note_intraday": "توسيع سجل الأسهم إلى 2010–2026 (8 سنوات OOS) وسجل الكريبتو إلى 2018–2026؛ والأطر اللحظية تخضع لبوابة تغطية OOS ≥ 180 يومًا.",
        },
        "total_trials_tested": len(experiment_log),
        "multiple_testing_summary": {
            "total_parameter_trials": len(experiment_log),
            "cumulative_trials_all_time": n_cumulative_trials,
            "empirical_trial_sr_std": round(empirical_trial_sr_std, 4),
            "bonferroni_alpha": bonferroni_alpha,
            "dsr_certified_threshold": dsr_cert_bar,
            "dev_raw_p_lt_005": sum(1 for e in experiment_log if e["dev_metrics"]["p_value_r"] < 0.05),
            "dev_bh_fdr_lt_005": sum(1 for e in experiment_log if e["dev_bh_fdr_q"] < 0.05),
        },
        "baselines": baselines,
        "strategies": strategy_results,
        "_oos_trades_map": strategy_oos_trades_for_portfolio,
    }
