"""Standalone Speculative Intraday/Swing Hypotheses #14, #15, #16 (4H, 1H, 15m).

Bull-Wick Pullback-to-Trend Swing Architecture (motivated by STRKUSDT Dec 2026 wave structure):
- Strictly causal (zero lookahead): signals generated at bar t close -> entry filled at bar t+1 open.
- Exploits repeating leverage-flush dips to rising EMA50/EMA100 support inside an active local uptrend
  (EMA50 > EMA200), taking systematic profits at swing targets so Spot traders step out into cash
  before recurring -10%..-22% down-swings and re-buy the next flush.
- Includes a clearly separated non-Spot diagnostic helper for Bear-Wick short-fade testing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.strategies.base import (
    STATUS_INVALIDATED,
    STATUS_NEAR,
    STATUS_TRIGGERED,
    STATUS_WATCH,
    BaseStrategy,
    RadarSignalSnapshot,
    StrategyMeta,
)
from ebs_radar.strategies.indicators import atr, ema, prior_rolling_min, rsi


def _fmt_px(val: float) -> str:
    if val >= 1000:
        return f"{val:,.1f}"
    if val >= 10:
        return f"{val:,.2f}"
    if val >= 0.1:
        return f"{val:,.4f}"
    return f"{val:,.5f}"


class _BaseBullWickSwing(BaseStrategy):
    """Shared strictly causal Bull-Wick pullback engine parameterized by timeframe horizon."""

    bars_per_day: float = 6.0
    max_hold_bars: int = 24
    min_atr_pct: float = 0.010
    max_atr_pct: float = 0.120

    def generate_signals(
        self,
        df: pd.DataFrame,
        bench_df: pd.DataFrame,
        params: dict[str, Any],
        min_dollar_vol: float = 1_000_000.0,
        min_history_bars: int = 220,
    ) -> pd.DataFrame:
        rsi_thresh = float(params["rsi_thresh"])
        atr_stop = float(params["atr_stop"])
        target_r = float(params["target_r"])

        o = df["open"]
        h = df["high"]
        l = df["low"]
        c = df["close"]
        dv = df["dollar_volume"]

        e20 = ema(c, 20)
        e50 = ema(c, 50)
        e200 = ema(c, 200)
        a14 = atr(df, 14)
        r5 = rsi(c, 5)

        hist_ok = pd.Series(np.arange(len(df)), index=df.index) >= min_history_bars
        win_liq = max(int(round(self.bars_per_day * 5)), 20)
        daily_eq_dv = dv.rolling(win_liq, min_periods=max(10, win_liq // 2)).median() * self.bars_per_day
        liq_ok = daily_eq_dv >= min_dollar_vol

        atr_pct = a14 / c.replace(0.0, np.nan)
        vol_ok = (atr_pct >= self.min_atr_pct) & (atr_pct <= self.max_atr_pct)

        # Local uptrend structure without hard BTC lock (allows decoupled leaders like STRK)
        trend_ok = (e50 > e200) & (c >= e200)

        # Pullback into rising EMA50/EMA200 support zone + short-term oversold exhaustion
        near_support = (l <= e50 + 0.5 * a14) & (c >= e200)
        oversold = (r5 <= rsi_thresh) | (r5.shift(1) <= rsi_thresh)

        # Bull-Wick / Reclaim confirmation at bar t close
        bar_rng = (h - l).replace(0.0, np.nan)
        lower_wick = np.minimum(o, c) - l
        lower_wick_ratio = lower_wick / bar_rng
        prev_mid = (h.shift(1) + l.shift(1)) * 0.5
        bull_confirm = (c > o) & ((lower_wick_ratio >= 0.35) | (c > prev_mid))

        eligible = (hist_ok & liq_ok & vol_ok & trend_ok).fillna(False)
        entry = (eligible & near_support & oversold & bull_confirm).fillna(False)

        # Structural stop below recent 3-bar swing low / ATR cushion
        low3 = pd.concat([l, prior_rolling_min(l, 2)], axis=1).min(axis=1)
        raw_stop = np.minimum(low3 * 0.997, c - atr_stop * a14)
        # Clamp stop distance within [1.2 ATR, 4.0 ATR]
        stop_px = np.minimum(raw_stop, c - 1.2 * a14)
        stop_px = np.maximum(stop_px, c - 4.0 * a14)
        stop_px = np.maximum(stop_px, c * 0.75)
        stop_s = pd.Series(stop_px, index=df.index, dtype=float)

        risk_dist = (c - stop_s).clip(lower=1e-9)
        target_s = c + target_r * risk_dist

        # Exit on structure breakdown (2 consecutive closes below EMA200) or overextension exhaustion
        exit_sig = ((c < e200) & (c.shift(1) < e200.shift(1))).fillna(False)

        return pd.DataFrame(
            {
                "eligible": eligible,
                "entry_signal": entry,
                "exit_signal": exit_sig,
                "stop_price": stop_s,
                "target_price": target_s,
                "trail_atr_mult": pd.Series(1.8, index=df.index, dtype=float),
                "trail_activation_r": pd.Series(1.2, index=df.index, dtype=float),
                "max_hold": pd.Series(self.max_hold_bars, index=df.index, dtype=int),
                "atr": a14,
                "ema50": e50,
                "ema200": e200,
                "rsi5": r5,
            },
            index=df.index,
        )

    def evaluate_latest(
        self,
        symbol: str,
        df: pd.DataFrame,
        bench_df: pd.DataFrame,
        params: dict[str, Any],
        min_dollar_vol: float = 1_000_000.0,
        min_history_bars: int = 220,
    ) -> RadarSignalSnapshot | None:
        if len(df) < min_history_bars + 5:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        last = df.iloc[-1]
        s_last = sig.iloc[-1]
        c = float(last["close"])
        a = float(s_last["atr"]) if pd.notna(s_last["atr"]) else 0.0
        e50 = float(s_last["ema50"]) if pd.notna(s_last["ema50"]) else np.nan
        r5 = float(s_last["rsi5"]) if pd.notna(s_last["rsi5"]) else 50.0
        st = float(s_last["stop_price"]) if pd.notna(s_last["stop_price"]) else np.nan
        tp = float(s_last["target_price"]) if pd.notna(s_last["target_price"]) else np.nan
        target_r = float(params["target_r"])
        if np.isnan(e50) or np.isnan(st) or a <= 0:
            return None

        if bool(s_last["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"ارتداد ذيل شرائي عند EMA50 ({_fmt_px(e50)}) بعد تشبع RSI5={r5:.0f}"
        elif bool(s_last["eligible"]) and c <= e50 + 1.0 * a:
            status = STATUS_NEAR
            reason = f"قرب دعم EMA50 ({_fmt_px(e50)}) في اتجاه صاعد (RSI5={r5:.0f})"
        elif bool(s_last["eligible"]):
            status = STATUS_WATCH
            reason = f"اتجاه صاعد (EMA50 > EMA200) بانتظار تراجع نحو {_fmt_px(e50)}"
        else:
            status = STATUS_INVALIDATED
            reason = "خارج شروط الاتجاه الصاعد أو السيولة"

        return RadarSignalSnapshot(
            symbol=symbol,
            market="crypto_spot",
            timeframe=self.meta.timeframe.upper(),
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"ارتداد صاعد قرب EMA50 ({_fmt_px(e50)})",
            invalidation_level=st,
            invalidation_text=f"أسفل {_fmt_px(st)}",
            target_rr_text=f"{_fmt_px(tp)} ({target_r:.1f}R)",
            short_reason=reason,
            closed_price=c,
            closed_bar_time_utc=df.index[-1].isoformat(),
            atr_value=a,
            details={"ema50": round(e50, 6), "rsi5": round(r5, 1)},
        )


class CryptoSwingBullWick4H(_BaseBullWickSwing):
    bars_per_day = 6.0
    max_hold_bars = 24
    min_atr_pct = 0.012
    max_atr_pct = 0.120

    meta = StrategyMeta(
        strategy_id="CR_SWING_BULLWICK_4H",
        name_ar="مضاربة ارتداد الذيل الصاعد (كريبتو 4H)",
        name_en="Crypto Bull-Wick Swing Pullback (4H)",
        market="crypto_spot",
        timeframe="4h",
        paradigm="intraday_swing_pullback",
        rationale_ar="التقاط تراجعات تصفية الرافعة السريعة عند EMA50 داخل اتجاه صاعد وجني الربح قبل الموجة الهابطة التالية.",
        rules_ar="EMA50 > EMA200، ملامسة EMA50 + تشبع RSI(5)، وشمعة ارتداد شرائية خضراء بذيل سفلي أو استرداد منتصف الشمعة السابقة.",
        risk_rules_ar="وقف أسفل قاع 3 شموع/ATR، هدف مضاربي 1.8R–2.5R مع وقف متحرك بعد 1.2R وحد زمني 4 أيام.",
        regimes_ar="مناسبة للعملات المتوسطة النشطة ذات الموجات الصاعدة المتكررة؛ ضعيفة في الانهيارات الحادة.",
        param_grid={"rsi_thresh": [30, 40], "atr_stop": [1.8, 2.5], "target_r": [1.8, 2.5]},
        default_params={"rsi_thresh": 30, "atr_stop": 2.5, "target_r": 2.5},
        expected_hold_bars=12,
    )


class CryptoSwingBullWick1H(_BaseBullWickSwing):
    bars_per_day = 24.0
    max_hold_bars = 48
    min_atr_pct = 0.006
    max_atr_pct = 0.090

    meta = StrategyMeta(
        strategy_id="CR_SWING_BULLWICK_1H",
        name_ar="مضاربة ارتداد الذيل الصاعد (كريبتو 1H)",
        name_en="Crypto Bull-Wick Swing Pullback (1H)",
        market="crypto_spot",
        timeframe="1h",
        paradigm="intraday_swing_pullback",
        rationale_ar="نسخة فريم الساعة المطابقة لهيكل موجات STRKUSDT لالتقاط ارتدادات الدعم المتحرك وتكرار الصفقات.",
        rules_ar="EMA50 > EMA200 على 1H، ملامسة EMA50 + تشبع RSI(5)، وتأكيد شمعة خضراء بذيل سفلي/استرداد.",
        risk_rules_ar="وقف 2.0–2.8 ATR، هدف 1.8R–2.5R مع وقف متحرك بعد 1.2R وحد زمني 48 ساعة.",
        regimes_ar="مناسبة للموجات الساعية النشطة؛ تتأثر بشدة بالانزلاق والسبريد إذا ارتفعت التكاليف.",
        param_grid={"rsi_thresh": [25, 35], "atr_stop": [2.0, 2.8], "target_r": [1.8, 2.5]},
        default_params={"rsi_thresh": 25, "atr_stop": 2.8, "target_r": 2.5},
        expected_hold_bars=18,
    )


class CryptoSwingScalp15M(_BaseBullWickSwing):
    bars_per_day = 96.0
    max_hold_bars = 32
    min_atr_pct = 0.003
    max_atr_pct = 0.060

    meta = StrategyMeta(
        strategy_id="CR_SWING_SCALP_15M",
        name_ar="مضاربة سريعة بالذيل الصاعد (كريبتو 15m)",
        name_en="Crypto Bull-Wick Intraday Scalp (15m)",
        market="crypto_spot",
        timeframe="15m",
        paradigm="intraday_scalp_pullback",
        rationale_ar="اختبار عملي لقدرة المضاربة السريعة على 15m على تحقيق ميزة صافية عند 0% عمولة ومقارنتها بتكلفة السبريد.",
        rules_ar="EMA50 > EMA200 على 15m، ملامسة EMA50 + تشبع RSI(5)، وتأكيد ارتداد شرائي مع حد زمني 8 ساعات.",
        risk_rules_ar="وقف 2.2–3.8 ATR، هدف 2.0R، وقف متحرك 1.8 ATR بعد 1.2R.",
        regimes_ar="عالية التكرار وحساسة جدًا لأي سبريد أو انزلاق.",
        param_grid={"rsi_thresh": [20, 30], "atr_stop": [2.2, 3.0, 3.8], "target_r": [2.0]},
        default_params={"rsi_thresh": 20, "atr_stop": 3.0, "target_r": 2.0},
        expected_hold_bars=12,
    )


def simulate_bear_wick_short_diagnostic(
    df: pd.DataFrame,
    side_cost_bps: float = 0.0,
    start_ts: pd.Timestamp | None = None,
    end_ts: pd.Timestamp | None = None,
    rsi_thresh: float = 80.0,
    atr_stop: float = 2.0,
    target_r: float = 2.0,
    max_hold: int = 18,
) -> list[float]:
    """Causal non-Spot diagnostic ONLY: short overextended Bear-Wick blow-offs (returns list of R-multiples).

    Explicitly OUTSIDE EBS-D Radar Phase 1 (Spot Long-Only) — used purely to quantify whether
    fading/shorting down-swings historically has positive expectancy or gets crushed by squeezes.
    """
    if len(df) < 220:
        return []
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    idx = df.index

    e20 = ema(df["close"], 20).to_numpy(dtype=float)
    a14 = atr(df, 14).to_numpy(dtype=float)
    r5 = rsi(df["close"], 5).to_numpy(dtype=float)

    cost_frac = side_cost_bps / 10000.0
    rs: list[float] = []
    in_pos = False
    entry_exec = 0.0
    stop_lv = 0.0
    target_lv = 0.0
    risk_ps = 1.0
    entry_i = 0

    start_i = 210
    if start_ts is not None:
        start_i = max(start_i, int(idx.searchsorted(start_ts, side="left")))

    for i in range(start_i, len(df)):
        ts = idx[i]
        if (not in_pos) and (end_ts is not None) and (ts > end_ts):
            break
        if in_pos:
            exited = False
            exit_raw = 0.0
            if o[i] >= stop_lv:
                exit_raw = o[i]; exited = True
            elif h[i] >= stop_lv:
                # Conservative: stop first if both stop and target hit in same bar
                exit_raw = stop_lv; exited = True
            elif l[i] <= target_lv:
                exit_raw = target_lv; exited = True
            elif (i - entry_i) >= max_hold:
                exit_raw = c[i]; exited = True
            if exited:
                exit_exec = exit_raw * (1.0 + cost_frac)
                pnl_ps = entry_exec - exit_exec
                rs.append(float(pnl_ps / max(risk_ps, 1e-9)))
                in_pos = False
            continue

        # Check signal at bar i-1 close -> short at bar i open
        j = i - 1
        if np.isnan(e20[j]) or np.isnan(a14[j]) or a14[j] <= 0 or np.isnan(r5[j]):
            continue
        rng_j = h[j] - l[j]
        if rng_j <= 0:
            continue
        upper_wick_ratio = (h[j] - max(o[j], c[j])) / rng_j
        overext = (c[j] > e20[j] + 2.2 * a14[j]) and (r5[j] >= rsi_thresh or r5[j - 1] >= rsi_thresh)
        bear_wick = (c[j] < o[j]) and (upper_wick_ratio >= 0.35)
        if overext and bear_wick:
            if start_ts is not None and ts < start_ts:
                continue
            if end_ts is not None and ts > end_ts:
                continue
            entry_raw = o[i]
            stop_lv = max(h[j] * 1.003, entry_raw + atr_stop * a14[j])
            if entry_raw >= stop_lv:
                continue
            entry_exec = entry_raw * (1.0 - cost_frac)
            risk_ps = stop_lv * (1.0 + cost_frac) - entry_exec
            if risk_ps <= 0:
                continue
            target_lv = entry_raw - target_r * (stop_lv - entry_raw)
            entry_i = i
            in_pos = True

    return rs
