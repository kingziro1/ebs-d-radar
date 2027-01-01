"""Hypothesis #17: Transparent, strictly causal Gold Morning Star strategy + Buy-Stop simulator.

Faithfully implements the 3-rule strategy from zerotrade_ai ("Gold Morning Star Strategy"):
1. Trend Filter: Close[t] > MA(14) AND Close[t] > MA(200) (opposite for Short/Evening Star).
2. 3-Candle Pattern (Morning Star on t-2, t-1, t):
   - C1 (t-2): falling red bar (body >= 40% of range, range >= 0.5 ATR)
   - C2 (t-1): small indecision star (body <= star_max_ratio * range AND <= 55% of C1 body)
   - C3 (t):   strong rising green bar (body >= 45% of range AND closes >= midpoint of C1 body)
3. Entry Trigger: Pending Buy Stop at High[t] (valid for order_expiry bars), cancelled if Stop hit first.
4. Stop Loss & Target: Stop = min(Low[t-2..t]), Target = Trigger + 2.0 * Risk (2R).

Zero lookahead guaranteed: signals use only bars <= t, pending orders only active from t+1 onwards,
with conservative intra-bar stop-first conflict handling and realistic gap-through fills.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.backtest.engine import Trade
from ebs_radar.strategies.indicators import atr, ema, sma


def detect_morning_evening_stars(
    df: pd.DataFrame,
    ma_type: str = "SMA",
    star_max_ratio: float = 0.50,
    min_history_bars: int = 210,
) -> pd.DataFrame:
    """Detect causal Morning Star (long) and Evening Star (short) setups on closed bars."""
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]

    ma_fn = sma if ma_type.upper() == "SMA" else ema
    ma14 = ma_fn(c, 14)
    ma200 = ma_fn(c, 200)
    a14 = atr(df, 14)

    rng = (h - l).replace(0.0, np.nan)
    body = (c - o).abs()
    hist_ok = pd.Series(np.arange(len(df)), index=df.index) >= min_history_bars

    # Candle 1 (t-2), Candle 2 (t-1), Candle 3 (t)
    o1, c1, b1, r1, a1 = o.shift(2), c.shift(2), body.shift(2), rng.shift(2), a14.shift(2)
    b2, r2 = body.shift(1), rng.shift(1)
    c1_mid = (o1 + c1) * 0.5

    c2_small = (b2 <= star_max_ratio * r2) & (b2 <= 0.55 * b1)

    # Morning Star (Long)
    long_trend = (c > ma14) & (c > ma200)
    c1_bear = (c1 < o1) & (b1 >= 0.40 * r1) & (r1 >= 0.50 * a1)
    c3_bull = (c > o) & (body >= 0.45 * rng) & (c >= c1_mid)
    long_stop = pd.concat([l.shift(2), l.shift(1), l], axis=1).min(axis=1)
    long_trig = h
    long_risk_ok = (long_trig - long_stop) >= (0.50 * a14)
    long_setup = (hist_ok & long_trend & c1_bear & c2_small & c3_bull & long_risk_ok).fillna(False)

    # Evening Star (Short — exact mirror, used ONLY for Gold diagnostic verification)
    short_trend = (c < ma14) & (c < ma200)
    c1_bull = (c1 > o1) & (b1 >= 0.40 * r1) & (r1 >= 0.50 * a1)
    c3_bear = (c < o) & (body >= 0.45 * rng) & (c <= c1_mid)
    short_stop = pd.concat([h.shift(2), h.shift(1), h], axis=1).max(axis=1)
    short_trig = l
    short_risk_ok = (short_stop - short_trig) >= (0.50 * a14)
    short_setup = (hist_ok & short_trend & c1_bull & c2_small & c3_bear & short_risk_ok).fillna(False)

    return pd.DataFrame(
        {
            "long_setup": long_setup,
            "long_trigger": long_trig,
            "long_stop": long_stop,
            "short_setup": short_setup,
            "short_trigger": short_trig,
            "short_stop": short_stop,
            "atr": a14,
            "ma14": ma14,
            "ma200": ma200,
        },
        index=df.index,
    )


def simulate_morning_star_trades(
    symbol: str,
    market: str,
    timeframe: str,
    strategy_id: str,
    df: pd.DataFrame,
    setups: pd.DataFrame,
    side_cost_bps: float = 0.0,
    order_expiry: int = 1,
    target_r: float = 2.0,
    allow_short: bool = False,
    start_ts: pd.Timestamp | None = None,
    end_ts: pd.Timestamp | None = None,
    risk_budget_usd: float = 1000.0,
    max_notional_usd: float = 100_000.0,
    max_hold_bars: int = 120,
    regime_series: pd.Series | None = None,
) -> list[Trade]:
    """Strictly causal Buy-Stop / Sell-Stop simulator with conservative intra-bar stop-first conflict handling."""
    n = len(df)
    if n < 220:
        return []

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    idx = df.index

    l_set = setups["long_setup"].to_numpy(dtype=bool)
    l_trig = setups["long_trigger"].to_numpy(dtype=float)
    l_stop = setups["long_stop"].to_numpy(dtype=float)
    s_set = setups["short_setup"].to_numpy(dtype=bool)
    s_trig = setups["short_trigger"].to_numpy(dtype=float)
    s_stop = setups["short_stop"].to_numpy(dtype=float)

    cost_frac = side_cost_bps / 10000.0
    trades: list[Trade] = []

    in_pos = False
    pos_side = 0  # +1 long, -1 short
    entry_i = 0
    signal_ts = None
    entry_raw = 0.0
    entry_exec = 0.0
    stop_lv = 0.0
    target_lv = 0.0
    risk_ps = 1.0
    shares = 0.0
    entry_regime = "تذبذب"

    # Pending stop order state
    pend_side = 0
    pend_trig = 0.0
    pend_stop = 0.0
    pend_expire_i = -1
    pend_sig_ts = None

    # Pre-align regime labels for speed
    reg_arr: list[str] | None = None
    if regime_series is not None and not regime_series.empty:
        reg_arr = [str(x) for x in regime_series.reindex(idx, method="ffill").fillna("تذبذب").to_numpy()]

    start_i = 210
    if start_ts is not None:
        start_i = max(start_i, int(idx.searchsorted(start_ts, side="left")))

    for i in range(start_i, n):
        bar_ts = idx[i]
        if (not in_pos) and (end_ts is not None) and (bar_ts > end_ts):
            break

        # 1. Manage open position
        if in_pos:
            exited = False
            exit_raw = 0.0
            exit_reason = ""
            conflict = False

            if pos_side == 1:
                if opens[i] <= stop_lv:
                    exit_raw = opens[i]; exit_reason = "stop_gap"; exited = True
                elif opens[i] >= target_lv:
                    exit_raw = opens[i]; exit_reason = "target_gap"; exited = True
                else:
                    hit_s = lows[i] <= stop_lv
                    hit_t = highs[i] >= target_lv
                    if hit_s and hit_t:
                        exit_raw = stop_lv; exit_reason = "stop_conservative_conflict"; conflict = True; exited = True
                    elif hit_s:
                        exit_raw = stop_lv; exit_reason = "stop"; exited = True
                    elif hit_t:
                        exit_raw = target_lv; exit_reason = "target"; exited = True
                    elif (i - entry_i) >= max_hold_bars:
                        exit_raw = closes[i]; exit_reason = "time_exit"; exited = True
            else:
                if opens[i] >= stop_lv:
                    exit_raw = opens[i]; exit_reason = "stop_gap"; exited = True
                elif opens[i] <= target_lv:
                    exit_raw = opens[i]; exit_reason = "target_gap"; exited = True
                else:
                    hit_s = highs[i] >= stop_lv
                    hit_t = lows[i] <= target_lv
                    if hit_s and hit_t:
                        exit_raw = stop_lv; exit_reason = "stop_conservative_conflict"; conflict = True; exited = True
                    elif hit_s:
                        exit_raw = stop_lv; exit_reason = "stop"; exited = True
                    elif hit_t:
                        exit_raw = target_lv; exit_reason = "target"; exited = True
                    elif (i - entry_i) >= max_hold_bars:
                        exit_raw = closes[i]; exit_reason = "time_exit"; exited = True

            if exited:
                if pos_side == 1:
                    exit_exec = exit_raw * (1.0 - cost_frac)
                    gross_pnl = shares * (exit_raw - entry_raw)
                    net_pnl = shares * (exit_exec - entry_exec)
                else:
                    exit_exec = exit_raw * (1.0 + cost_frac)
                    gross_pnl = shares * (entry_raw - exit_raw)
                    net_pnl = shares * (entry_exec - exit_exec)
                costs = shares * (entry_raw * cost_frac + exit_raw * cost_frac)
                r_mult = net_pnl / max(shares * risk_ps, 1e-9)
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
                        initial_stop=stop_lv,
                        risk_per_share=risk_ps,
                        shares=shares,
                        notional_usd=shares * entry_exec,
                        gross_pnl_usd=gross_pnl,
                        dividends_usd=0.0,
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
                pos_side = 0
            continue

        # 2. Check if prior bar i-1 generated a new setup (replaces expired or empty pending order)
        if l_set[i - 1]:
            pend_side = 1
            pend_trig = l_trig[i - 1]
            pend_stop = l_stop[i - 1]
            pend_expire_i = i + order_expiry - 1
            pend_sig_ts = idx[i - 1]
        elif allow_short and s_set[i - 1]:
            pend_side = -1
            pend_trig = s_trig[i - 1]
            pend_stop = s_stop[i - 1]
            pend_expire_i = i + order_expiry - 1
            pend_sig_ts = idx[i - 1]

        # 3. Check pending Buy-Stop / Sell-Stop trigger on bar i
        if pend_side != 0:
            if i > pend_expire_i:
                pend_side = 0
                continue
            if start_ts is not None and bar_ts < start_ts:
                continue
            if end_ts is not None and bar_ts > end_ts:
                pend_side = 0
                continue

            triggered = False
            fill_raw = 0.0
            if pend_side == 1:
                if opens[i] <= pend_stop:
                    pend_side = 0
                    continue
                if opens[i] >= pend_trig:
                    # Gap above Buy Stop: fill at realistic Open (skip extreme gaps > 0.5x planned risk)
                    if (opens[i] - pend_trig) <= 0.5 * max(pend_trig - pend_stop, 1e-9):
                        fill_raw = opens[i]; triggered = True
                    else:
                        pend_side = 0; continue
                elif highs[i] >= pend_trig:
                    fill_raw = pend_trig; triggered = True
            else:
                if opens[i] >= pend_stop:
                    pend_side = 0
                    continue
                if opens[i] <= pend_trig:
                    if (pend_trig - opens[i]) <= 0.5 * max(pend_stop - pend_trig, 1e-9):
                        fill_raw = opens[i]; triggered = True
                    else:
                        pend_side = 0; continue
                elif lows[i] <= pend_trig:
                    fill_raw = pend_trig; triggered = True

            if triggered:
                entry_raw = fill_raw
                stop_lv = pend_stop
                if pend_side == 1:
                    entry_exec = entry_raw * (1.0 + cost_frac)
                    risk_ps = entry_exec - stop_lv * (1.0 - cost_frac)
                    target_lv = entry_raw + target_r * (entry_raw - stop_lv)
                else:
                    entry_exec = entry_raw * (1.0 - cost_frac)
                    risk_ps = stop_lv * (1.0 + cost_frac) - entry_exec
                    target_lv = entry_raw - target_r * (stop_lv - entry_raw)

                if risk_ps <= 0:
                    pend_side = 0
                    continue
                shares = min(risk_budget_usd / risk_ps, max_notional_usd / max(entry_exec, 1e-9))
                if shares <= 0:
                    pend_side = 0
                    continue

                pos_side = pend_side
                entry_i = i
                signal_ts = pend_sig_ts
                entry_regime = reg_arr[i] if reg_arr is not None else "تذبذب"
                in_pos = True
                pend_side = 0

                # Conservative same-bar stop/target check on fill bar i
                hit_s = (lows[i] <= stop_lv) if pos_side == 1 else (highs[i] >= stop_lv)
                hit_t = (highs[i] >= target_lv) if pos_side == 1 else (lows[i] <= target_lv)
                if hit_s or hit_t:
                    conflict = hit_s and hit_t
                    exit_raw = stop_lv if hit_s else target_lv
                    exit_reason = "stop_entry_bar_conflict" if conflict else ("stop_entry_bar" if hit_s else "target_entry_bar")
                    if pos_side == 1:
                        exit_exec = exit_raw * (1.0 - cost_frac)
                        gross_pnl = shares * (exit_raw - entry_raw)
                        net_pnl = shares * (exit_exec - entry_exec)
                    else:
                        exit_exec = exit_raw * (1.0 + cost_frac)
                        gross_pnl = shares * (entry_raw - exit_raw)
                        net_pnl = shares * (entry_exec - exit_exec)
                    costs = shares * (entry_raw * cost_frac + exit_raw * cost_frac)
                    r_mult = net_pnl / max(shares * risk_ps, 1e-9)
                    ret_pct = net_pnl / max(shares * entry_exec, 1e-9)
                    trades.append(
                        Trade(
                            symbol=symbol, market=market, timeframe=timeframe, strategy_id=strategy_id,
                            signal_time=signal_ts, entry_time=bar_ts, exit_time=bar_ts,
                            entry_price=entry_exec, exit_price=exit_exec, initial_stop=stop_lv,
                            risk_per_share=risk_ps, shares=shares, notional_usd=shares * entry_exec,
                            gross_pnl_usd=gross_pnl, dividends_usd=0.0, costs_usd=costs, net_pnl_usd=net_pnl,
                            r_multiple=float(r_mult), return_pct=float(ret_pct), bars_held=0,
                            exit_reason=exit_reason, entry_regime=entry_regime, intrabar_conflict=conflict,
                        )
                    )
                    in_pos = False
                    pos_side = 0
            elif i >= pend_expire_i:
                pend_side = 0

    return trades


def run_ftmo_monte_carlo(
    r_multiples: list[float],
    risk_pct: float = 0.01,
    n_sims: int = 1000,
    trades_per_year: float = 100.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate 1,000 FTMO-style challenges (+10% target, -10% max loss) via bootstrap of actual OOS trades."""
    if len(r_multiples) < 10:
        return {"available": False, "reason": "too_few_trades"}
    rng = np.random.default_rng(seed)
    arr = np.array(r_multiples, dtype=float)
    max_trades_1yr = max(int(round(trades_per_year)), 20)
    passed = 0
    failed = 0
    timed_out = 0
    pass_days: list[float] = []

    for _ in range(n_sims):
        seq = rng.choice(arr, size=max_trades_1yr, replace=True)
        eq = 1.0
        done = False
        for k, r in enumerate(seq, start=1):
            eq += float(r) * risk_pct  # FTMO fixed 1% of initial balance ($1,000 on $100K)
            if eq <= 0.90:
                failed += 1
                done = True
                break
            if eq >= 1.10:
                passed += 1
                pass_days.append((k / trades_per_year) * 365.0)
                done = True
                break
        if not done:
            timed_out += 1

    return {
        "available": True,
        "n_sims": n_sims,
        "pass_rate_pct": round(passed / n_sims * 100.0, 1),
        "fail_rate_pct": round(failed / n_sims * 100.0, 1),
        "timeout_rate_pct": round(timed_out / n_sims * 100.0, 1),
        "median_pass_days": round(float(np.median(pass_days)), 0) if pass_days else None,
    }
