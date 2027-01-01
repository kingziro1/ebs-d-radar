"""Standalone Additional Hypothesis #13: CR_DECOUPLED_VCP_4H.

Crypto Spot Mid-Cap Decoupled Post-Ignition VCP Breakout (4H):
- Designed from first principles (and motivated by forensic analysis of idiosyncratic catalyst breakouts
  such as FRAX/USDT in Dec 2026) as an INDEPENDENT hypothesis separate from the core 12 strategies.
- Strictly causal (zero lookahead): all signals evaluated at closed bar t -> filled at bar t+1 open.
- Uses real Binance Spot aggressive-buyer flow (taker_buy_ratio = taker_buy_quote_vol / quote_vol).
- Includes strict Anti-Chase cap (blocks extended climax candles >12% above coil ceiling or >3.5 ATR).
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
from ebs_radar.strategies.indicators import (
    align_benchmark,
    atr,
    ema,
    prior_rolling_max,
    prior_rolling_min,
    sma,
)


def _fmt_px(val: float) -> str:
    if val >= 1000:
        return f"{val:,.1f}"
    if val >= 10:
        return f"{val:,.2f}"
    if val >= 0.1:
        return f"{val:,.4f}"
    return f"{val:,.6f}"


class CryptoDecoupledVCP4H(BaseStrategy):
    """Hypothesis #13: Mid-Cap Decoupled Post-Ignition VCP Breakout on 4H."""

    meta = StrategyMeta(
        strategy_id="CR_DECOUPLED_VCP_4H",
        name_ar="اختراق انكماش ما بعد المحفّز المنفصل (عملات متوسطة 4H)",
        name_en="Crypto Mid-Cap Decoupled Post-Ignition VCP (4H)",
        market="crypto_spot",
        timeframe="4h",
        paradigm="decoupled_catalyst_vcp",
        rationale_ar=(
            "في العملات متوسطة السيولة، تصنع المحفّزات الخاصة موجة إشعال أولى تنفصل بحدة عن بيتكوين، "
            "يليها انكماش تقلب وجفاف حجم فوق المتوسطات الصاعدة قبل موجة اختراق ثانية، مع قفل منع المطاردة."
        ),
        rules_ar=(
            "سيولة يومية مكافئة ≥ $1M، نبضة حجم أولى ≥ 4x خلال 14 يومًا وصعود ≥ 20% عن القاع، "
            "قوة نسبية ضد BTC ≥ +20% فوق EMA50 > EMA200، انكماش تقلب وجفاف حجم 6 شموع (< 0.75x)، "
            "ثم إغلاق 4H فوق سقف القاعدة بحجم ≥ vol_mult وشراء فوري ≥ 52% وبمسافة ≤ 12% عن السقف."
        ),
        risk_rules_ar=(
            "تكلفة مشددة 100 bps ذهابًا وإيابًا، مخاطرة مصغرة (0.50% عند صعود BTC و0.35% عند هبوطه)، "
            "وقف هيكلي أسفل القاعدة (1.5–3.5 ATR)، هدف 2.5R–3.5R مع وقف متحرك 2.0 ATR بعد 1.5R وحد زمني 7 أيام."
        ),
        regimes_ar=(
            "مصممة للعمل حتى في الأسواق المتذبذبة والهابطة لبيتكوين عند وجود انفصال سعري حقيقي؛ "
            "عالية المخاطرة بسبب فخاخ التصريف السريع والانزلاق السعري في العملات المتوسطة."
        ),
        param_grid={
            "coil_len": [12, 18],
            "vol_mult": [2.0, 3.0],
            "target_r": [2.5, 3.5],
        },
        default_params={"coil_len": 12, "vol_mult": 2.0, "target_r": 2.5},
        expected_hold_bars=18,
    )

    def generate_signals(
        self,
        df: pd.DataFrame,
        bench_df: pd.DataFrame,
        params: dict[str, Any],
        min_dollar_vol: float = 1_000_000.0,
        min_history_bars: int = 240,
    ) -> pd.DataFrame:
        coil_len = int(params["coil_len"])
        vol_mult = float(params["vol_mult"])
        target_r = float(params["target_r"])
        atr_stop = 2.5

        close = df["close"]
        high = df["high"]
        low = df["low"]
        vol = df["volume"]
        dvol = df["dollar_volume"]
        tb_ratio = (
            df["taker_buy_ratio"]
            if "taker_buy_ratio" in df.columns
            else pd.Series(0.55, index=df.index, dtype=float)
        )

        # Causally aligned BTCUSDT 4H benchmark
        btc = align_benchmark(df.index, bench_df)
        btc_close = btc["close"] if "close" in btc.columns else pd.Series(np.nan, index=df.index)

        # Indicators (strictly causal)
        e50 = ema(close, 50)
        e200 = ema(close, 200)
        a14 = atr(df, 14)

        # Liquidity & history gates (6 x 4H bars = 1 day equivalent)
        hist_ok = pd.Series(np.arange(len(df)), index=df.index) >= min_history_bars
        daily_eq_dv = dvol.rolling(60, min_periods=30).median() * 6.0
        liq_ok = daily_eq_dv >= min_dollar_vol
        trend_ok = (close > e50) & (e50 > e200)

        # Stage 1: Ignition footprint in prior 14 days (84 x 4H bars, strictly prior to current bar)
        vol_sma120_prev = sma(vol, 120).shift(1)
        ignition_bar = vol >= (4.0 * vol_sma120_prev)
        had_ignition = ignition_bar.shift(1).rolling(84, min_periods=12).max().fillna(0.0) >= 1.0

        low_14d_prev = prior_rolling_min(low, 84)
        lift_from_low = (close.shift(1) / low_14d_prev.replace(0.0, np.nan)) - 1.0
        lifted_ok = lift_from_low >= 0.20

        # Idiosyncratic Decoupling vs BTC over 14 days (84 bars)
        asset_ret_84 = close.pct_change(84)
        btc_ret_84 = btc_close.pct_change(84)
        rs_spread = asset_ret_84 - btc_ret_84
        decoupled_ok = rs_spread >= 0.20

        # Stage 2: Coil / Volatility Contraction & Volume Dry-Up (strictly on prior bars t-coil_len..t-1)
        atr_max_14d = a14.shift(1).rolling(84, min_periods=24).max()
        vol_contracted = a14.shift(1) <= (0.85 * atr_max_14d)

        coil_high = prior_rolling_max(high, coil_len)
        coil_low = prior_rolling_min(low, coil_len)
        coil_width = (coil_high - coil_low) / coil_low.replace(0.0, np.nan)
        tight_coil = (coil_width > 0.01) & (coil_width <= 0.25)

        dryup_vol_6 = vol.shift(1).rolling(6, min_periods=6).mean()
        vol_sma60_prev = vol.shift(1).rolling(60, min_periods=30).mean()
        vol_dryup = dryup_vol_6 < (0.75 * vol_sma60_prev)

        # Stage 3: Breakout trigger + aggressive taker-buy confirmation + Anti-Chase cap
        vol_sma42_prev = sma(vol, 42).shift(1)
        breakout = close > coil_high
        vol_confirm = vol >= (vol_mult * vol_sma42_prev)
        buyer_confirm = tb_ratio >= 0.52
        ext_above_coil = (close / coil_high.replace(0.0, np.nan)) - 1.0
        bar_range = high - low
        anti_chase = (ext_above_coil <= 0.12) & (bar_range <= 3.5 * a14)

        eligible = (
            hist_ok
            & liq_ok
            & trend_ok
            & had_ignition
            & lifted_ok
            & decoupled_ok
            & vol_contracted
            & tight_coil
        ).fillna(False)

        entry = (
            eligible
            & vol_dryup
            & breakout
            & vol_confirm
            & buyer_confirm
            & anti_chase
        ).fillna(False)

        # Structural coil invalidation clamped within [1.5 ATR, 3.5 ATR]
        raw_stop = np.maximum(coil_low * 0.99, close - atr_stop * a14)
        stop_px = np.minimum(raw_stop, close - 1.5 * a14)
        stop_px = np.maximum(stop_px, close - 3.5 * a14)
        stop_px = np.maximum(stop_px, close * 0.70)
        stop_s = pd.Series(stop_px, index=df.index, dtype=float)

        risk_dist = (close - stop_s).clip(lower=1e-9)
        target_s = close + target_r * risk_dist

        # Exit on 2 consecutive 4H closes below EMA50 (in addition to stop, target, trailing stop, and max_hold)
        exit_sig = ((close < e50) & (close.shift(1) < e50.shift(1))).fillna(False)

        return pd.DataFrame(
            {
                "eligible": eligible,
                "entry_signal": entry,
                "exit_signal": exit_sig,
                "stop_price": stop_s,
                "target_price": target_s,
                "trail_atr_mult": pd.Series(2.0, index=df.index, dtype=float),
                "trail_activation_r": pd.Series(1.5, index=df.index, dtype=float),
                "max_hold": pd.Series(42, index=df.index, dtype=int),
                "atr": a14,
                # Diagnostic helpers (causal)
                "coil_high": coil_high,
                "coil_low": coil_low,
                "rs_spread": rs_spread,
                "vol_dryup": vol_dryup.fillna(False),
                "anti_chase_blocked": (
                    eligible & vol_dryup & breakout & vol_confirm & buyer_confirm & (~anti_chase)
                ).fillna(False),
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
        min_history_bars: int = 240,
    ) -> RadarSignalSnapshot | None:
        if len(df) < min_history_bars + 5:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        last = df.iloc[-1]
        s_last = sig.iloc[-1]
        c = float(last["close"])
        a = float(s_last["atr"]) if pd.notna(s_last["atr"]) else 0.0
        ch = float(s_last["coil_high"]) if pd.notna(s_last["coil_high"]) else np.nan
        cl = float(s_last["coil_low"]) if pd.notna(s_last["coil_low"]) else np.nan
        rs = float(s_last["rs_spread"]) if pd.notna(s_last["rs_spread"]) else 0.0
        st = float(s_last["stop_price"]) if pd.notna(s_last["stop_price"]) else np.nan
        tp = float(s_last["target_price"]) if pd.notna(s_last["target_price"]) else np.nan
        target_r = float(params["target_r"])
        tb = float(last["taker_buy_ratio"]) if "taker_buy_ratio" in df.columns else 0.5

        if np.isnan(ch) or np.isnan(st) or a <= 0:
            return None

        bar_ts = df.index[-1].isoformat()
        if bool(s_last["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"انفصال +{rs*100:.0f}% ضد BTC واختراق انكماش بحجم وشراء فوري {tb*100:.0f}%"
        elif bool(s_last["anti_chase_blocked"]):
            status = STATUS_INVALIDATED
            reason = "اختراق ممتد فوق حد منع المطاردة (+12%) — يُمنع اللحاق بالقمة"
        elif bool(s_last["eligible"]) and bool(s_last["vol_dryup"]) and c >= ch * 0.96:
            status = STATUS_NEAR
            reason = f"انكماش وجفاف حجم قرب السقف ({_fmt_px(ch)}) بانفصال +{rs*100:.0f}% ضد BTC"
        elif bool(s_last["eligible"]):
            status = STATUS_WATCH
            reason = f"بصمة موجة إشعال وانفصال +{rs*100:.0f}% ضد BTC بانتظار اختراق السقف"
        else:
            return None

        return RadarSignalSnapshot(
            symbol=symbol,
            market="crypto_spot",
            timeframe="4H",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق 4H فوق {_fmt_px(ch)} (حتى {_fmt_px(ch * 1.12)})",
            invalidation_level=st,
            invalidation_text=f"أسفل {_fmt_px(st)}",
            target_rr_text=f"{_fmt_px(tp)} ({target_r:.1f}R + وقف متحرك)",
            short_reason=reason,
            closed_price=c,
            closed_bar_time_utc=bar_ts,
            atr_value=a,
            details={
                "rs_spread_14d_pct": round(rs * 100.0, 2),
                "coil_high": round(ch, 6),
                "coil_low": round(cl, 6) if not np.isnan(cl) else None,
                "taker_buy_ratio": round(tb, 3),
                "vol_dryup": bool(s_last["vol_dryup"]),
            },
        )
