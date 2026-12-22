"""Strictly causal bar-by-bar backtest engine.

Key guarantees:
1. Zero lookahead: signal evaluated at bar t close -> entry filled at bar t+1 open.
2. Realistic costs: fee + half-spread + slippage applied symmetrically on entry and exit.
3. Conservative intra-bar conflict policy (explicitly declared):
   If both stop-loss and take-profit lie within [low, high] of the same bar,
   assume STOP-LOSS is hit first.
4. Gap-through stops: if bar open <= stop_level, exit fills at open (not stop) with costs.
5. Total return accuracy: cash dividends received during holding period are credited explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Trade:
    symbol: str
    market: str
    timeframe: str
    strategy_id: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    initial_stop: float
    risk_per_share: float
    shares: float
    notional_usd: float
    gross_pnl_usd: float
    dividends_usd: float
    costs_usd: float
    net_pnl_usd: float
    r_multiple: float
    return_pct: float
    bars_held: int
    exit_reason: str
    entry_regime: str = "تذبذب"
    intrabar_conflict: bool = False


def simulate_symbol_trades(
    symbol: str,
    market: str,
    timeframe: str,
    strategy_id: str,
    df: pd.DataFrame,
    signals: pd.DataFrame,
    side_cost_bps: float,
    start_ts: pd.Timestamp | None = None,
    end_ts: pd.Timestamp | None = None,
    risk_budget_usd: float = 750.0,
    max_notional_usd: float = 15000.0,
    regime_series: pd.Series | None = None,
) -> tuple[list[Trade], pd.Series]:
    """Run causal trade simulation for a single symbol and return (trades, active_position_mask).

    Entries are only accepted if `entry_time` falls within [start_ts, end_ts].
    """
    cost_frac = side_cost_bps / 10000.0
    n = len(df)
    if n < 5:
        return [], pd.Series(False, index=df.index)

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    divs = df["dividend"].to_numpy(dtype=float) if "dividend" in df.columns else np.zeros(n)
    idx = df.index

    entry_sig = signals["entry_signal"].to_numpy(dtype=bool)
    exit_sig = signals["exit_signal"].to_numpy(dtype=bool)
    sig_stop = signals["stop_price"].to_numpy(dtype=float)
    sig_target = signals["target_price"].to_numpy(dtype=float)
    sig_trail = signals["trail_atr_mult"].to_numpy(dtype=float)
    sig_trail_act = signals["trail_activation_r"].to_numpy(dtype=float)
    sig_max_hold = signals["max_hold"].to_numpy(dtype=int)
    sig_atr = signals["atr"].to_numpy(dtype=float)

    trades: list[Trade] = []
    active_mask = np.zeros(n, dtype=bool)

    in_pos = False
    pending_exit_next_open = False
    pending_exit_reason = ""

    entry_i = 0
    signal_ts = None
    entry_raw = 0.0
    entry_exec = 0.0
    stop_level = 0.0
    initial_stop = 0.0
    target_level = np.nan
    trail_mult = np.nan
    trail_act_r = 0.0
    max_hold = 60
    risk_per_share = 1.0
    shares = 0.0
    highest_close = 0.0
    div_acc = 0.0
    entry_regime = "تذبذب"

    start_i = 1
    if start_ts is not None:
        pos = int(idx.searchsorted(start_ts, side="left"))
        start_i = max(1, pos)

    for i in range(start_i, n):
        bar_ts = idx[i]
        if (not in_pos) and (end_ts is not None) and (bar_ts > end_ts):
            break

        # 1. Manage open position on bar i
        if in_pos:
            active_mask[i] = True
            # Credit cash dividend on ex-dividend date while holding
            if divs[i] > 0:
                div_acc += shares * divs[i]

            exited = False
            exit_raw = 0.0
            exit_reason = ""
            conflict = False

            # Scheduled market exit from prior bar's close signal or max_hold
            if pending_exit_next_open:
                exit_raw = opens[i]
                exit_reason = pending_exit_reason
                exited = True
            else:
                # Check gap-down through stop at open first
                if opens[i] <= stop_level:
                    exit_raw = opens[i]
                    exit_reason = "stop_gap"
                    exited = True
                else:
                    hit_stop = lows[i] <= stop_level
                    hit_target = (not np.isnan(target_level)) and (highs[i] >= target_level)
                    if hit_stop and hit_target:
                        # CONSERVATIVE DECLARED ASSUMPTION: Stop-loss hit before target within same bar
                        exit_raw = stop_level
                        exit_reason = "stop_conservative_conflict"
                        conflict = True
                        exited = True
                    elif hit_stop:
                        exit_raw = stop_level
                        exit_reason = "stop"
                        exited = True
                    elif hit_target:
                        exit_raw = target_level
                        exit_reason = "target"
                        exited = True

            if exited:
                exit_exec = exit_raw * (1.0 - cost_frac)
                gross_pnl = shares * (exit_raw - entry_raw)
                costs = shares * (entry_raw * cost_frac + exit_raw * cost_frac)
                net_pnl = shares * (exit_exec - entry_exec) + div_acc
                r_mult = net_pnl / max(shares * risk_per_share, 1e-9)
                ret_pct = net_pnl / max(shares * entry_exec, 1e-9)
                trades.append(
                    Trade(
                        symbol=symbol,
                        market=market,
                        timeframe=timeframe,
                        strategy_id=strategy_id,
                        signal_time=signal_ts,
                        entry_time=idx[entry_i],
                        exit_time=bar_ts,
                        entry_price=entry_exec,
                        exit_price=exit_exec,
                        initial_stop=initial_stop,
                        risk_per_share=risk_per_share,
                        shares=shares,
                        notional_usd=shares * entry_exec,
                        gross_pnl_usd=gross_pnl,
                        dividends_usd=div_acc,
                        costs_usd=costs,
                        net_pnl_usd=net_pnl,
                        r_multiple=float(r_mult),
                        return_pct=float(ret_pct),
                        bars_held=i - entry_i,
                        exit_reason=exit_reason,
                        entry_regime=entry_regime,
                        intrabar_conflict=conflict,
                    )
                )
                in_pos = False
                pending_exit_next_open = False
                pending_exit_reason = ""
                continue

            # Still open at bar i close: update trailing stop causally for bar i+1 onwards
            if closes[i] > highest_close:
                highest_close = closes[i]
            if not np.isnan(trail_mult) and not np.isnan(sig_atr[i]):
                unrealized_r = (highest_close - entry_exec) / max(risk_per_share, 1e-9)
                if unrealized_r >= trail_act_r:
                    new_stop = highest_close - trail_mult * sig_atr[i]
                    if new_stop > stop_level:
                        stop_level = new_stop

            # Check end-of-bar exit signal or max holding time -> execute at bar i+1 open
            bars_held = i - entry_i
            if exit_sig[i]:
                pending_exit_next_open = True
                pending_exit_reason = "signal_exit"
            elif bars_held >= max_hold:
                pending_exit_next_open = True
                pending_exit_reason = "time_exit"
            continue

        # 2. Not in position: check if prior bar (i-1) generated an entry signal -> fill at bar i open
        if entry_sig[i - 1]:
            if start_ts is not None and bar_ts < start_ts:
                continue
            if end_ts is not None and bar_ts > end_ts:
                continue
            prev_stop = sig_stop[i - 1]
            prev_atr = sig_atr[i - 1]
            if np.isnan(prev_stop) or np.isnan(prev_atr) or prev_atr <= 0:
                continue
            open_px = opens[i]
            # If bar gaps down below invalidation stop at the open, thesis is already broken -> skip entry
            if open_px <= prev_stop:
                continue

            entry_raw = open_px
            entry_exec = entry_raw * (1.0 + cost_frac)
            # Keep original stop distance anchored safely if open gapped up
            raw_dist = max(closes[i - 1] - prev_stop, 0.5 * prev_atr)
            initial_stop = min(prev_stop, entry_raw - 0.5 * prev_atr)
            if (entry_raw - initial_stop) > 2.2 * raw_dist:
                # Gap-up too extreme (>2.2x planned risk) -> skip chasing
                continue
            stop_level = initial_stop
            risk_per_share = entry_exec - initial_stop * (1.0 - cost_frac)
            if risk_per_share <= 0:
                continue

            # Fixed fractional risk sizing capped by max position notional
            raw_shares = risk_budget_usd / risk_per_share
            max_shares = max_notional_usd / entry_exec
            shares = min(raw_shares, max_shares)
            if shares <= 0:
                continue

            prev_target = sig_target[i - 1]
            if not np.isnan(prev_target):
                orig_rr = (prev_target - closes[i - 1]) / max(closes[i - 1] - prev_stop, 1e-9)
                target_level = entry_raw + orig_rr * (entry_raw - initial_stop)
            else:
                target_level = np.nan

            trail_mult = sig_trail[i - 1]
            trail_act_r = float(sig_trail_act[i - 1]) if not np.isnan(sig_trail_act[i - 1]) else 0.0
            max_hold = int(sig_max_hold[i - 1])
            entry_i = i
            signal_ts = idx[i - 1]
            highest_close = closes[i]
            div_acc = 0.0
            in_pos = True
            active_mask[i] = True

            if regime_series is not None and bar_ts in regime_series.index:
                entry_regime = str(regime_series.loc[bar_ts])
            else:
                entry_regime = "تذبذب"

            # Check immediate intra-bar stop/target on entry bar itself (strict conservative handling)
            hit_stop = lows[i] <= stop_level
            hit_target = (not np.isnan(target_level)) and (highs[i] >= target_level)
            if hit_stop or hit_target:
                conflict = hit_stop and hit_target
                exit_raw = stop_level if hit_stop else target_level
                exit_reason = "stop_entry_bar_conflict" if conflict else ("stop_entry_bar" if hit_stop else "target_entry_bar")
                exit_exec = exit_raw * (1.0 - cost_frac)
                gross_pnl = shares * (exit_raw - entry_raw)
                costs = shares * (entry_raw * cost_frac + exit_raw * cost_frac)
                net_pnl = shares * (exit_exec - entry_exec)
                r_mult = net_pnl / max(shares * risk_per_share, 1e-9)
                ret_pct = net_pnl / max(shares * entry_exec, 1e-9)
                trades.append(
                    Trade(
                        symbol=symbol,
                        market=market,
                        timeframe=timeframe,
                        strategy_id=strategy_id,
                        signal_time=signal_ts,
                        entry_time=bar_ts,
                        exit_time=bar_ts,
                        entry_price=entry_exec,
                        exit_price=exit_exec,
                        initial_stop=initial_stop,
                        risk_per_share=risk_per_share,
                        shares=shares,
                        notional_usd=shares * entry_exec,
                        gross_pnl_usd=gross_pnl,
                        dividends_usd=0.0,
                        costs_usd=costs,
                        net_pnl_usd=net_pnl,
                        r_multiple=float(r_mult),
                        return_pct=float(ret_pct),
                        bars_held=0,
                        exit_reason=exit_reason,
                        entry_regime=entry_regime,
                        intrabar_conflict=conflict,
                    )
                )
                in_pos = False
                continue

            # Update trailing / exit check on entry bar close for bar i+1
            if exit_sig[i]:
                pending_exit_next_open = True
                pending_exit_reason = "signal_exit"

    # Close any position still open at end of period (mark-to-market at last closed bar)
    if in_pos:
        last_i = n - 1
        exit_raw = closes[last_i]
        exit_exec = exit_raw * (1.0 - cost_frac)
        gross_pnl = shares * (exit_raw - entry_raw)
        costs = shares * (entry_raw * cost_frac + exit_raw * cost_frac)
        net_pnl = shares * (exit_exec - entry_exec) + div_acc
        r_mult = net_pnl / max(shares * risk_per_share, 1e-9)
        ret_pct = net_pnl / max(shares * entry_exec, 1e-9)
        trades.append(
            Trade(
                symbol=symbol,
                market=market,
                timeframe=timeframe,
                strategy_id=strategy_id,
                signal_time=signal_ts,
                entry_time=idx[entry_i],
                exit_time=idx[last_i],
                entry_price=entry_exec,
                exit_price=exit_exec,
                initial_stop=initial_stop,
                risk_per_share=risk_per_share,
                shares=shares,
                notional_usd=shares * entry_exec,
                gross_pnl_usd=gross_pnl,
                dividends_usd=div_acc,
                costs_usd=costs,
                net_pnl_usd=net_pnl,
                r_multiple=float(r_mult),
                return_pct=float(ret_pct),
                bars_held=last_i - entry_i,
                exit_reason="end_of_sample",
                entry_regime=entry_regime,
                intrabar_conflict=False,
            )
        )

    return trades, pd.Series(active_mask, index=df.index)
