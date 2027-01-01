"""Six pre-registered, economically motivated trading strategies across Crypto Spot and US Equities."""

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
    bollinger_width_percentile,
    ema,
    prior_rolling_max,
    prior_rolling_min,
    rolling_vwap,
    rsi,
    session_vwap,
    sma,
)


def _fmt_price(px: float) -> str:
    if px >= 1000:
        return f"{px:,.1f}"
    if px >= 10:
        return f"{px:,.2f}"
    if px >= 1:
        return f"{px:.3f}"
    return f"{px:.4f}"


def _base_liquidity_mask(df: pd.DataFrame, min_dollar_vol: float, min_history_bars: int) -> pd.Series:
    bar_num = pd.Series(np.arange(len(df)), index=df.index)
    liq = df["dollar_volume"].rolling(20, min_periods=10).median() >= min_dollar_vol
    return (bar_num >= min_history_bars) & liq


# ==============================================================================
# 1. CRYPTO SPOT: Regime-Filtered Donchian Trend Breakout (1D)
# ==============================================================================
class CryptoDonchianBreakout1D(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="CR_MOM_DONCHIAN_1D",
        name_ar="اختراق زخم دونشيان (كريبتو)",
        name_en="Crypto Regime-Filtered Donchian Breakout (1D)",
        market="crypto_spot",
        timeframe="1d",
        paradigm="trend_breakout",
        rationale_ar="التقاط استمرارية الزخم الصاعد في العملات الرقمية مع تصفية الأسواق الهابطة عبر اتجاه بيتكوين.",
        rules_ar="تأهل: BTC > SMA100 والأصل > SMA100 وسيولة ≥ 10M$. دخول: إغلاق فوق قمة breakout_len يومًا بحجم ≥ المتوسط. خروج: وقف متحرك 2.5 ATR أو كسر نظام BTC لـ 3 أيام أو حد 60 يومًا.",
        risk_rules_ar="مخاطرة 0.75% من رأس المال لكل صفقة (1R) عند الإبطال، بحد أقصى 15% للمركز الواحد.",
        regimes_ar="مناسبة: الاتجاهات الصاعدة والتوسع السعري. غير مناسبة: التذبذب العرضي الضيق.",
        param_grid={"breakout_len": [20, 30, 50], "atr_stop": [2.0, 2.5, 3.0]},
        default_params={"breakout_len": 30, "atr_stop": 2.5},
        expected_hold_bars=25,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        blen = int(params["breakout_len"])
        atr_stop = float(params["atr_stop"])

        bench = align_benchmark(df.index, bench_df)
        btc_sma100 = sma(bench["close"], 100)
        btc_bull = bench["close"] > btc_sma100
        btc_bear_3d = (~btc_bull).rolling(3, min_periods=3).sum() >= 3

        s100 = sma(df["close"], 100)
        a14 = atr(df, 14)
        atr_pct = a14 / df["close"]
        vol_avg = sma(df["volume"], 20)
        donch_hi = prior_rolling_max(df["high"], blen)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol, min_history_bars)
        eligible = liq_ok & btc_bull & (df["close"] > s100) & (atr_pct >= 0.015) & (atr_pct <= 0.15)
        raw_breakout = eligible & (df["close"] > donch_hi) & (df["volume"] >= 1.0 * vol_avg)
        # Verified Order-Flow No-Exhaustion guard (A/B ablation: improved WF, Holdout, PF, DD, & Sharpe)
        if "taker_buy_ratio" in df.columns:
            tb_ratio = df["taker_buy_ratio"].astype(float)
            no_exhaustion = tb_ratio >= 0.48
        else:
            tb_ratio = pd.Series(np.nan, index=df.index, dtype=float)
            no_exhaustion = pd.Series(True, index=df.index, dtype=bool)
        entry = raw_breakout & no_exhaustion
        exit_sig = btc_bear_3d

        stop_px = df["close"] - atr_stop * a14
        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": np.nan,
                "trail_atr_mult": 2.5,
                "trail_activation_r": 0.5,
                "max_hold": 60,
                "atr": a14,
                "breakout_level": donch_hi,
                "sma100": s100,
                "btc_bull": btc_bull.fillna(False),
                "exhaustion_blocked": (raw_breakout & (~no_exhaustion)).fillna(False),
                "taker_buy_ratio": tb_ratio,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < max(min_history_bars, 110):
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.03
        hi = float(row["breakout_level"]) if pd.notna(row["breakout_level"]) else close * 1.05
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.5 * a14
        risk = max(close - stop_px, 1e-9)
        ref_target = close + 3.0 * risk

        btc_bull = bool(row["btc_bull"])
        bench_aligned = align_benchmark(df.index, bench_df)
        btc_c = float(bench_aligned["close"].iloc[-1])
        btc_s100 = float(sma(bench_aligned["close"], 100).iloc[-1])
        dist_pct = (hi - close) / close
        tb_val = float(row["taker_buy_ratio"]) if pd.notna(row["taker_buy_ratio"]) else None
        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"أغلق فوق قمة {int(params['breakout_len'])} يومًا مع تأكيد نظام بيتكوين والسيولة."
        elif bool(row["exhaustion_blocked"]):
            status = STATUS_INVALIDATED
            tb_txt = f" ({tb_val*100:.0f}%)" if tb_val is not None else ""
            reason = f"اختراق مرفوض بسبب استنزاف/بيع مبادر كثيف في شمعة الإغلاق{tb_txt}."
        elif bool(row["eligible"]) and 0.0 <= dist_pct <= 0.035:
            status = STATUS_NEAR
            reason = f"يبعد {dist_pct*100:.1f}% عن اختراق قمة {int(params['breakout_len'])} يومًا داخل اتجاه صاعد."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "فوق متوسط 100 يوم مع نظام سوق إيجابي وبانتظار زخم الاختراق."
        elif not btc_bull:
            status = STATUS_INVALIDATED
            reason = f"نظام السوق هابط: BTC ({_fmt_price(btc_c)}) أسفل SMA100 ({_fmt_price(btc_s100)}) — امتناع عن الشراء."
        else:
            status = STATUS_INVALIDATED
            reason = "الأصل أسفل متوسط 100 يوم أو السيولة دون الحد المعتمد."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="1D",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق فوق {_fmt_price(hi)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"متحرك / مرجع {_fmt_price(ref_target)} (3.0R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={
                "breakout_level": hi,
                "sma100": float(row["sma100"]) if pd.notna(row["sma100"]) else None,
                "btc_regime_bull": bool(row["btc_bull"]),
                "taker_buy_ratio": round(tb_val, 3) if tb_val is not None else None,
                "distance_to_trigger_pct": round(dist_pct * 100.0, 2),
                "params": params,
            },
        )


# ==============================================================================
# 2. CRYPTO SPOT: Trend Pullback Continuation (1D)
# ==============================================================================
class CryptoPullbackEMA1D(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="CR_PULLBACK_EMA_1D",
        name_ar="ارتداد تصحيحي في اتجاه صاعد (كريبتو)",
        name_en="Crypto Trend Pullback Continuation (1D)",
        market="crypto_spot",
        timeframe="1d",
        paradigm="pullback",
        rationale_ar="شراء التراجعات المؤقتة قرب EMA20 داخل اتجاه صاعد مؤكد بعد تصفية المراكز قصيرة الأجل.",
        rules_ar="تأهل: BTC > SMA100 وEMA20 > EMA50 > SMA150 وعائد 60 يومًا موجب. دخول: RSI(4) ≤ العتبة مع ملامسة EMA20 وإغلاق صاعد. خروج: هدف target_r أو كسر EMA50 أو حد 20 يومًا.",
        risk_rules_ar="وقف أسفل أدنى 5 أيام أو atr_stop*ATR (أيهما أوسع ضمن حد المخاطرة 0.75%).",
        regimes_ar="مناسبة: الاتجاهات الصاعدة المتدرجة. غير مناسبة: الانعكاسات الحادة والأسواق الهابطة.",
        param_grid={"rsi_thresh": [35, 45], "atr_stop": [1.8, 2.2], "target_r": [2.0, 2.5]},
        default_params={"rsi_thresh": 40, "atr_stop": 2.0, "target_r": 2.5},
        expected_hold_bars=10,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        rsi_th = float(params["rsi_thresh"])
        atr_stop = float(params["atr_stop"])
        target_r = float(params["target_r"])

        bench = align_benchmark(df.index, bench_df)
        btc_bull = bench["close"] > sma(bench["close"], 100)

        e20 = ema(df["close"], 20)
        e50 = ema(df["close"], 50)
        s150 = sma(df["close"], 150)
        a14 = atr(df, 14)
        r4 = rsi(df["close"], 4)
        ret60 = df["close"].pct_change(60)
        low5 = prior_rolling_min(df["low"], 5)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol, min_history_bars)
        eligible = liq_ok & btc_bull & (e20 > e50) & (e50 > s150) & (ret60 > 0)

        near_ema20 = (df["low"] <= e20 + 0.6 * a14) & (df["close"] >= e20 - 0.8 * a14)
        oversold_recent = (r4 <= rsi_th) | (r4.shift(1) <= rsi_th)
        bull_reclaim = (df["close"] > df["open"]) & (df["close"] > df["close"].shift(1))

        entry = eligible & near_ema20 & oversold_recent & bull_reclaim
        exit_sig = df["close"] < e50

        stop_px = np.minimum(low5.fillna(df["close"] - atr_stop * a14), df["close"] - atr_stop * a14)
        risk = (df["close"] - stop_px).clip(lower=0.5 * a14)
        target_px = df["close"] + target_r * risk

        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": target_px,
                "trail_atr_mult": np.nan,
                "trail_activation_r": 0.0,
                "max_hold": 20,
                "atr": a14,
                "ema20": e20,
                "ema50": e50,
                "rsi4": r4,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < max(min_history_bars, 160):
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.03
        e20 = float(row["ema20"]) if pd.notna(row["ema20"]) else close
        r4 = float(row["rsi4"]) if pd.notna(row["rsi4"]) else 50.0
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.0 * a14
        target_px = float(row["target_price"]) if pd.notna(row["target_price"]) else close + 2.0 * (close - stop_px)
        rr = float(params["target_r"])

        zone_lo = e20 - 0.5 * a14
        zone_hi = e20 + 0.5 * a14
        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = "ارتداد صاعد مؤكد من منطقة EMA20 بعد تشبع بيعي قصير داخل اتجاه صاعد."
        elif bool(row["eligible"]) and (close <= e20 + 0.9 * a14 or r4 <= float(params["rsi_thresh"]) + 8):
            status = STATUS_NEAR
            reason = f"السعر قريب من منطقة دعم EMA20 (RSI4={r4:.0f}) وبانتظار شمعة إغلاق صاعدة."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "الاتجاه الصاعد مكتمل وبانتظار تراجع صحي نحو EMA20."
        else:
            status = STATUS_INVALIDATED
            reason = "ترتيب المتوسطات الصاعدة أو نظام بيتكوين غير متحقق حاليًا."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="1D",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"{_fmt_price(zone_lo)} – {_fmt_price(zone_hi)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"{_fmt_price(target_px)} ({rr:.1f}R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"ema20": e20, "rsi4": round(r4, 1), "params": params},
        )


# ==============================================================================
# 3. CRYPTO SPOT: 4H Volatility Contraction Breakout (4H)
# ==============================================================================
class CryptoVolSqueeze4H(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="CR_VOL_SQUEEZE_4H",
        name_ar="انكماش تقلب واختراق (كريبتو 4H)",
        name_en="Crypto 4H Volatility Contraction Breakout",
        market="crypto_spot",
        timeframe="4h",
        paradigm="vol_squeeze",
        rationale_ar="اختبار ما إذا كان التوسع بعد انكماش التقلب على فريم 4 ساعات قادرًا على تجاوز تكاليف التنفيذ الفورية.",
        rules_ar="تأهل: أعلى العملات سيولة، إغلاق > EMA200 (4H)، عرض بولنجر ضمن أدنى 35% لـ 120 شمعة. دخول: اختراق قمة donchian_len بحجم ≥ 1.2x. خروج: هدف 2.5R أو وقف متحرك 2 ATR أو 60 شمعة.",
        risk_rules_ar="مخاطرة 0.75% عند الإبطال مع وقف atr_stop * ATR(14).",
        regimes_ar="مناسبة: الانتقال من الركود إلى توسع اتجاهي. ضعيفة: اختراقات كاذبة وتآكل التكاليف.",
        param_grid={"donchian_len": [20, 30], "atr_stop": [2.0, 2.5, 3.0]},
        default_params={"donchian_len": 20, "atr_stop": 2.5},
        expected_hold_bars=30,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        dlen = int(params["donchian_len"])
        atr_stop = float(params["atr_stop"])

        e200 = ema(df["close"], 200)
        a14 = atr(df, 14)
        bb_pct = bollinger_width_percentile(df["close"], 20, 120)
        squeeze_recent = bb_pct.rolling(6, min_periods=1).min() <= 0.35
        donch_hi = prior_rolling_max(df["high"], dlen)
        vol_avg = sma(df["volume"], 20)

        # 4H dollar volume per bar ~ daily / 6
        liq_ok = _base_liquidity_mask(df, min_dollar_vol / 6.0, max(min_history_bars, 220))
        eligible = liq_ok & (df["close"] > e200) & squeeze_recent
        entry = eligible & (df["close"] > donch_hi) & (df["volume"] >= 1.2 * vol_avg)
        exit_sig = df["close"] < e200

        stop_px = df["close"] - atr_stop * a14
        target_px = df["close"] + 2.5 * (df["close"] - stop_px)

        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": target_px,
                "trail_atr_mult": 2.0,
                "trail_activation_r": 1.0,
                "max_hold": 60,
                "atr": a14,
                "breakout_level": donch_hi,
                "bb_pct": bb_pct,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < 230:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.015
        hi = float(row["breakout_level"]) if pd.notna(row["breakout_level"]) else close * 1.02
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.5 * a14
        target_px = float(row["target_price"]) if pd.notna(row["target_price"]) else close + 2.5 * (close - stop_px)
        dist_pct = (hi - close) / close

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = "اختراق 4 ساعات بعد انكماش تقلب ملحوظ مع توسع في حجم التداول."
        elif bool(row["eligible"]) and 0.0 <= dist_pct <= 0.02:
            status = STATUS_NEAR
            reason = f"انكماش تقلب نشط ويبعد {dist_pct*100:.1f}% عن قمة الاختراق على 4H."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "تداول فوق EMA200 على 4H مع انضغاط تقلب بانتظار الاختراق."
        else:
            status = STATUS_INVALIDATED
            reason = "لا يوجد انكماش تقلب مؤهل أو السعر دون EMA200 على 4H."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="4H",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق فوق {_fmt_price(hi)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"{_fmt_price(target_px)} (2.5R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"breakout_level": hi, "bb_pct": float(row["bb_pct"]) if pd.notna(row["bb_pct"]) else None, "params": params},
        )


# ==============================================================================
# 4. US EQUITIES: Relative-Strength Trend Breakout (1D)
# ==============================================================================
class EquityRSBreakout1D(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="EQ_RS_BREAKOUT_1D",
        name_ar="اختراق قيادة الزخم النسبي (أسهم)",
        name_en="US Equity Relative-Strength Trend Breakout (1D)",
        market="us_equities",
        timeframe="1d",
        paradigm="trend_breakout",
        rationale_ar="استغلال الانجراف المؤسسي وتدوير القطاعات في الأسهم وصناديق المؤشرات المتفوقة نسبيًا على SPY.",
        rules_ar="تأهل: SPY > SMA200 والأصل > SMA150 وSMA50 > SMA150 وعائد 63 يومًا > SPY وسيولة ≥ 25M$. دخول: إغلاق قمة breakout_len يومًا. خروج: وقف متحرك 2.5 ATR أو كسر SMA50.",
        risk_rules_ar="مخاطرة 0.75% لكل صفقة، حد أقصى 15% من المحفظة، مع ضبط الارتباط القطاعي.",
        regimes_ar="مناسبة: الأسواق الصاعدة والاتجاهات القطاعية. ضعيفة: التقلبات الحادة والأسواق الهابطة.",
        param_grid={"breakout_len": [20, 40, 55], "atr_stop": [2.0, 2.5, 3.0]},
        default_params={"breakout_len": 40, "atr_stop": 2.5},
        expected_hold_bars=25,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        blen = int(params["breakout_len"])
        atr_stop = float(params["atr_stop"])

        bench = align_benchmark(df.index, bench_df)
        spy_sma200 = sma(bench["close"], 200)
        spy_bull = bench["close"] > spy_sma200
        spy_ret63 = bench["close"].pct_change(63)

        s50 = sma(df["close"], 50)
        s150 = sma(df["close"], 150)
        a14 = atr(df, 14)
        ret63 = df["close"].pct_change(63)
        rs_pos = ret63 > spy_ret63
        hi_close = prior_rolling_max(df["close"], blen)
        vol_avg = sma(df["volume"], 20)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol, min_history_bars)
        eligible = liq_ok & spy_bull & (df["close"] > s150) & (s50 > s150) & rs_pos
        entry = eligible & (df["close"] > hi_close) & (df["volume"] >= 1.0 * vol_avg)
        exit_sig = (df["close"] < s50) | (~spy_bull & (bench["close"] < spy_sma200 * 0.98))

        stop_px = df["close"] - atr_stop * a14
        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": np.nan,
                "trail_atr_mult": 2.5,
                "trail_activation_r": 0.5,
                "max_hold": 60,
                "atr": a14,
                "breakout_level": hi_close,
                "rs_diff_63d": ret63 - spy_ret63,
                "spy_bull": spy_bull.fillna(False),
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < max(min_history_bars, 205):
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.02
        hi = float(row["breakout_level"]) if pd.notna(row["breakout_level"]) else close * 1.03
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.5 * a14
        risk = max(close - stop_px, 1e-9)
        ref_target = close + 3.0 * risk
        dist_pct = (hi - close) / close
        rs_val = float(row["rs_diff_63d"]) * 100.0 if pd.notna(row["rs_diff_63d"]) else 0.0

        bench_aligned = align_benchmark(df.index, bench_df)
        spy_c = float(bench_aligned["close"].iloc[-1])
        spy_s200 = float(sma(bench_aligned["close"], 200).iloc[-1])
        spy_bull = bool(row["spy_bull"])
        spy_near_reclaim = (not spy_bull) and spy_s200 > 0 and ((spy_s200 - spy_c) / spy_s200 <= 0.02)
        s50_last = float(sma(df["close"], 50).iloc[-1])
        s150_last = float(sma(df["close"], 150).iloc[-1])
        asset_struct_ok = (close > s150_last) and (s50_last > s150_last) and (rs_val > 0)

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"سجل إغلاق قمة {int(params['breakout_len'])} يومًا بتفوق نسبي +{rs_val:.1f}% على SPY."
        elif bool(row["eligible"]) and 0.0 <= dist_pct <= 0.025:
            status = STATUS_NEAR
            reason = f"قائد نسبي (+{rs_val:.1f}% مقابل SPY) ويبعد {dist_pct*100:.1f}% عن قمة الاختراق."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = f"اتجاه صاعد وتفوق نسبي (+{rs_val:.1f}%) بانتظار اختراق القمة."
        elif spy_near_reclaim and asset_struct_ok:
            status = STATUS_WATCH
            reason = f"تفوق نسبي (+{rs_val:.1f}%) وبانتظار استعادة SPY لمتوسط 200 يوم ({_fmt_price(spy_s200)})."
        elif not spy_bull:
            status = STATUS_INVALIDATED
            reason = f"نظام السوق محايد/هابط: SPY ({_fmt_price(spy_c)}) أسفل SMA200 ({_fmt_price(spy_s200)})."
        else:
            status = STATUS_INVALIDATED
            reason = "غياب التفوق النسبي على SPY أو تراجع الاتجاه دون متوسط 150 يومًا."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="1D",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق فوق {_fmt_price(hi)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"متحرك / مرجع {_fmt_price(ref_target)} (3.0R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"breakout_level": hi, "rs_diff_63d_pct": round(rs_val, 2), "spy_bull": bool(row["spy_bull"]), "params": params},
        )


# ==============================================================================
# 5. US EQUITIES: Short-Term Mean Reversion in Long-Term Uptrend (1D)
# ==============================================================================
class EquityMeanRevUptrend1D(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="EQ_MEANREV_UPTREND_1D",
        name_ar="ارتداد قصير الأجل في اتجاه صاعد (أسهم)",
        name_en="US Equity Oversold Pullback in Uptrend (1D)",
        market="us_equities",
        timeframe="1d",
        paradigm="mean_reversion",
        rationale_ar="اقتناص علاوة توفير السيولة أثناء الهبوط المؤقت الحاد داخل اتجاه سنوي صاعد في الأسهم الأمريكية.",
        rules_ar="تأهل: SPY > SMA200 والأصل > SMA200 وتقلب ATR/Close < 6% وسيولة ≥ 25M$. دخول: RSI(2) ≤ العتبة وإغلاق < EMA10. خروج: إغلاق > EMA(exit_ema) أو هدف 2.0R أو 12 يومًا.",
        risk_rules_ar="وقف صارم عند atr_stop*ATR للوقاية من صدمات الأرباح، بمخاطرة 0.75% للمركز.",
        regimes_ar="مناسبة: الأسواق الصاعدة والجانبية المائلة للصعود. غير مناسبة: انهيارات السوق الكلية.",
        param_grid={"rsi2_thresh": [10, 15], "atr_stop": [2.0, 2.5], "exit_ema": [5, 10]},
        default_params={"rsi2_thresh": 10, "atr_stop": 2.5, "exit_ema": 5},
        expected_hold_bars=6,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        r2_th = float(params["rsi2_thresh"])
        atr_stop = float(params["atr_stop"])
        exit_ema_n = int(params["exit_ema"])

        bench = align_benchmark(df.index, bench_df)
        spy_bull = bench["close"] > sma(bench["close"], 200)

        s200 = sma(df["close"], 200)
        e10 = ema(df["close"], 10)
        e_exit = ema(df["close"], exit_ema_n)
        a14 = atr(df, 14)
        atr_pct = a14 / df["close"]
        r2 = rsi(df["close"], 2)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol, min_history_bars)
        eligible = liq_ok & spy_bull & (df["close"] > s200) & (atr_pct < 0.06)
        entry = eligible & (r2 <= r2_th) & (df["close"] < e10)
        exit_sig = df["close"] > e_exit

        stop_px = df["close"] - atr_stop * a14
        target_px = df["close"] + 2.0 * (df["close"] - stop_px)

        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": target_px,
                "trail_atr_mult": np.nan,
                "trail_activation_r": 0.0,
                "max_hold": 12,
                "atr": a14,
                "rsi2": r2,
                "ema_exit": e_exit,
                "sma200": s200,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < max(min_history_bars, 205):
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.015
        r2 = float(row["rsi2"]) if pd.notna(row["rsi2"]) else 50.0
        e_exit = float(row["ema_exit"]) if pd.notna(row["ema_exit"]) else close * 1.02
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.5 * a14
        risk = max(close - stop_px, 1e-9)
        est_rr = max((e_exit - close) / risk, 0.5)

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"تشبع بيعي حاد قصير الأجل (RSI2={r2:.0f}) داخل اتجاه سنوي صاعد."
        elif bool(row["eligible"]) and r2 <= float(params["rsi2_thresh"]) + 12:
            status = STATUS_NEAR
            reason = f"ضغط بيعي متزايد (RSI2={r2:.0f}) فوق SMA200 وقرب منطقة التفعيل."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "الأصل فوق SMA200 مع سوق إيجابي وبانتظار تراجع قصير للتشبع البيعي."
        else:
            status = STATUS_INVALIDATED
            reason = "الأصل أسفل SMA200 أو التقلب مرتفع خارج نطاق الارتداد الآمن."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="1D",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"RSI(2) ≤ {int(params['rsi2_thresh'])} قرب {_fmt_price(close)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"EMA{int(params['exit_ema'])} ({_fmt_price(e_exit)}) / {est_rr:.1f}R",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"rsi2": round(r2, 1), "ema_exit": e_exit, "params": params},
        )


# ==============================================================================
# 6. US EQUITIES: Volatility Contraction Base Breakout (1D)
# ==============================================================================
class EquityVCPBreakout1D(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="EQ_VCP_CONSOLIDATION_1D",
        name_ar="اختراق قاعدة انكماش التقلب (أسهم)",
        name_en="US Equity Volatility Contraction Base Breakout (1D)",
        market="us_equities",
        timeframe="1d",
        paradigm="vol_squeeze",
        rationale_ar="رصد التجميع المؤسسي وتناقص التقلب قرب القمة السنوية لالتقاط اختراق بعائد/مخاطرة غير متماثل.",
        rules_ar="تأهل: SPY > SMA200 والأصل > SMA150 وضمن 15% من قمة 252 يومًا وATR10/ATR50 ≤ النسبة. دخول: إغلاق فوق قمة 20 يومًا بحجم ≥ 1.1x. خروج: هدف target_r أو وقف متحرك بعد 1.5R أو 35 يومًا.",
        risk_rules_ar="وقف ضيق هيكلي أسفل القاعدة بمخاطرة 0.75% لكل صفقة.",
        regimes_ar="مناسبة: موجات الصعود المؤسسية. ضعيفة: أسواق التوزيع عالية التقلب.",
        param_grid={"contraction_ratio": [0.80, 0.90], "atr_stop": [1.8, 2.2], "target_r": [2.5, 3.0]},
        default_params={"contraction_ratio": 0.85, "atr_stop": 2.0, "target_r": 2.5},
        expected_hold_bars=18,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        cratio = float(params["contraction_ratio"])
        atr_stop = float(params["atr_stop"])
        target_r = float(params["target_r"])

        bench = align_benchmark(df.index, bench_df)
        spy_bull = bench["close"] > sma(bench["close"], 200)

        s150 = sma(df["close"], 150)
        a10 = atr(df, 10)
        a14 = atr(df, 14)
        a50 = atr(df, 50)
        ratio = a10 / a50.replace(0.0, np.nan)
        hi252 = df["high"].rolling(252, min_periods=180).max()
        near_52w = df["close"] >= 0.85 * hi252
        hi20 = prior_rolling_max(df["high"], 20)
        vol_avg = sma(df["volume"], 20)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol, min_history_bars)
        eligible = liq_ok & spy_bull & (df["close"] > s150) & near_52w & (ratio <= cratio)
        entry = eligible & (df["close"] > hi20) & (df["volume"] >= 1.1 * vol_avg)
        exit_sig = pd.Series(False, index=df.index)

        stop_px = df["close"] - atr_stop * a14
        target_px = df["close"] + target_r * (df["close"] - stop_px)

        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig,
                "stop_price": stop_px,
                "target_price": target_px,
                "trail_atr_mult": 2.2,
                "trail_activation_r": 1.5,
                "max_hold": 35,
                "atr": a14,
                "breakout_level": hi20,
                "vol_ratio": ratio,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < max(min_history_bars, 205):
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.015
        hi20 = float(row["breakout_level"]) if pd.notna(row["breakout_level"]) else close * 1.03
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.0 * a14
        target_px = float(row["target_price"]) if pd.notna(row["target_price"]) else close + 2.5 * (close - stop_px)
        dist_pct = (hi20 - close) / close
        vratio = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 1.0

        bench_aligned = align_benchmark(df.index, bench_df)
        spy_c = float(bench_aligned["close"].iloc[-1])
        spy_s200 = float(sma(bench_aligned["close"], 200).iloc[-1])
        spy_bull = spy_c > spy_s200
        spy_near_reclaim = (not spy_bull) and spy_s200 > 0 and ((spy_s200 - spy_c) / spy_s200 <= 0.02)
        s150_last = float(sma(df["close"], 150).iloc[-1])
        hi252_last = float(df["high"].tail(252).max())
        vcp_struct_ok = (close > s150_last) and (close >= 0.85 * hi252_last) and (vratio <= float(params["contraction_ratio"]))

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"اختراق قمة 20 يومًا بعد انكماش تقلب ({vratio:.2f}) قرب القمة السنوية."
        elif bool(row["eligible"]) and 0.0 <= dist_pct <= 0.025:
            status = STATUS_NEAR
            reason = f"قاعدة منكمشة التقلب ({vratio:.2f}) وتبعد {dist_pct*100:.1f}% عن نقطة الاختراق."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "انكماش تقلب قرب القمة السنوية بانتظار اختراق مصحوب بسيولة."
        elif spy_near_reclaim and vcp_struct_ok:
            status = STATUS_WATCH
            reason = f"قاعدة منكمشة ({vratio:.2f}) وبانتظار استعادة SPY لمتوسط 200 يوم ({_fmt_price(spy_s200)})."
        elif not spy_bull:
            status = STATUS_INVALIDATED
            reason = f"نظام السوق دون التأهل: SPY ({_fmt_price(spy_c)}) أسفل SMA200 ({_fmt_price(spy_s200)})."
        else:
            status = STATUS_INVALIDATED
            reason = "لم يتحقق انكماش التقلب أو ابتعد السعر عن القمة السنوية."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="1D",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق فوق {_fmt_price(hi20)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"{_fmt_price(target_px)} ({float(params['target_r']):.1f}R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"breakout_level": hi20, "vol_ratio": round(vratio, 2), "params": params},
        )


# ==============================================================================
# 7. CRYPTO SPOT (4H): Multi-Timeframe EMA Trend Breakout
# ==============================================================================
class CryptoTrendEMA4H(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="CR_TREND_EMA_4H",
        name_ar="اختراق اتجاهي متعدد الأطر (كريبتو 4H)",
        name_en="Crypto Multi-Timeframe EMA Trend Breakout (4H)",
        market="crypto_spot",
        timeframe="4h",
        paradigm="trend_breakout",
        rationale_ar="التقاط موجات الاتجاه الصاعد لعدة أيام على فريم 4H مع فلتر نظام BTC اليومي ووقف واسع يتجاوز تكلفة 50 bps.",
        rules_ar="تأهل: BTC 1D > SMA100، ترتيب EMA20 > EMA50 > EMA150 على 4H، وسيولة مؤهلة. دخول: إغلاق 4H فوق قمة breakout_len بحجم ≥ 1.1x. خروج: وقف متحرك 3.0 ATR أو كسر EMA20 < EMA50 أو 90 شمعة.",
        risk_rules_ar="مخاطرة 0.75% عند الإبطال مع وقف atr_stop * ATR(14).",
        regimes_ar="مناسبة: الاتجاهات الصاعدة الممتدة. ضعيفة: التذبذب الجانبي.",
        param_grid={"breakout_len": [24, 42], "atr_stop": [2.5, 3.0, 3.5]},
        default_params={"breakout_len": 24, "atr_stop": 3.0},
        expected_hold_bars=36,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        blen = int(params["breakout_len"])
        atr_stop = float(params["atr_stop"])

        # Causal higher-timeframe BTC 1D > SMA100 filter (shifted 1 day so intraday uses strictly prior closed day)
        btc_1d_bull = (bench_df["close"] > sma(bench_df["close"], 100)).shift(1).fillna(False)
        btc_bull = btc_1d_bull.reindex(df.index, method="ffill").fillna(False)

        e20 = ema(df["close"], 20)
        e50 = ema(df["close"], 50)
        e150 = ema(df["close"], 150)
        a14 = atr(df, 14)
        hi = prior_rolling_max(df["high"], blen)
        vol_avg = sma(df["volume"], 20)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol / 6.0, max(min_history_bars, 160))
        eligible = liq_ok & btc_bull & (e20 > e50) & (e50 > e150) & ((a14 / df["close"]) >= 0.008)
        entry = eligible & (df["close"] > hi) & (df["volume"] >= 1.1 * vol_avg)
        exit_sig = (e20 < e50) | (~btc_bull)

        stop_px = df["close"] - atr_stop * a14
        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": np.nan,
                "trail_atr_mult": 3.0,
                "trail_activation_r": 1.0,
                "max_hold": 90,
                "atr": a14,
                "breakout_level": hi,
                "btc_bull": btc_bull,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < 180:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.015
        hi = float(row["breakout_level"]) if pd.notna(row["breakout_level"]) else close * 1.03
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 3.0 * a14
        ref_target = close + 3.0 * max(close - stop_px, 1e-9)
        dist_pct = (hi - close) / close
        btc_bull = bool(row["btc_bull"])

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"اختراق 4H فوق قمة {int(params['breakout_len'])} شمعة ضمن ترتيب متوسطات صاعد ونظام BTC إيجابي."
        elif bool(row["eligible"]) and 0.0 <= dist_pct <= 0.02:
            status = STATUS_NEAR
            reason = f"اتجاه 4H صاعد ويبعد {dist_pct*100:.1f}% عن قمة الاختراق."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "ترتيب المتوسطات الصاعدة مكتمل على 4H وبانتظار اختراق القمة."
        elif not btc_bull:
            status = STATUS_INVALIDATED
            reason = "نظام السوق اليومي هابط (BTC أسفل SMA100) — امتناع عن الشراء على 4H."
        else:
            status = STATUS_INVALIDATED
            reason = "ترتيب المتوسطات الصاعدة على 4H غير مكتمل."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="4H",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق فوق {_fmt_price(hi)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"متحرك / مرجع {_fmt_price(ref_target)} (3.0R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"breakout_level": hi, "btc_bull": btc_bull, "params": params},
        )


# ==============================================================================
# 8. CRYPTO SPOT (1H): Liquidation-Sweep Mean Reversion in Uptrend
# ==============================================================================
class CryptoSweepMeanRev1H(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="CR_SWEEP_MEANREV_1H",
        name_ar="ارتداد استنزاف بيعي (كريبتو 1H)",
        name_en="Crypto 1H Exhaustion Sweep Mean Reversion",
        market="crypto_spot",
        timeframe="1h",
        paradigm="mean_reversion",
        rationale_ar="اقتناص ارتداد التصفية المفاجئة على فريم الساعة داخل اتجاه صاعد مؤكد مع حد أدنى للتقلب لتجاوز تكلفة 40 bps.",
        rules_ar="تأهل: BTC 1D > SMA100 والسعر > EMA200 على 1H وATR/Close ≥ 0.8%. دخول: RSI(3) ≤ العتبة وهبوط أسفل EMA20 - 1.5*ATR ثم شمعة ارتداد صاعدة. خروج: هدف target_r أو استعادة EMA20+0.8*ATR أو 48 ساعة.",
        risk_rules_ar="مخاطرة 0.75% مع وقف atr_stop * ATR(14) لحماية رأس المال من استمرار الهبوط.",
        regimes_ar="مناسبة: الاتجاهات الصاعدة عالية السيولة. غير مناسبة: الأسواق الهابطة.",
        param_grid={"rsi_thresh": [15, 25], "atr_stop": [2.5, 3.0], "target_r": [2.0, 2.5]},
        default_params={"rsi_thresh": 20, "atr_stop": 2.5, "target_r": 2.0},
        expected_hold_bars=18,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        r_th = float(params["rsi_thresh"])
        atr_stop = float(params["atr_stop"])
        target_r = float(params["target_r"])

        btc_1d_bull = (bench_df["close"] > sma(bench_df["close"], 100)).shift(1).fillna(False)
        btc_bull = btc_1d_bull.reindex(df.index, method="ffill").fillna(False)

        e20 = ema(df["close"], 20)
        e200 = ema(df["close"], 200)
        a14 = atr(df, 14)
        r3 = rsi(df["close"], 3)
        atr_pct = a14 / df["close"]

        liq_ok = _base_liquidity_mask(df, min_dollar_vol / 24.0, 220)
        eligible = liq_ok & btc_bull & (df["close"] > e200) & (atr_pct >= 0.008)

        stretched = (df["low"] <= e20 - 1.5 * a14) | (df["low"].shift(1) <= e20.shift(1) - 1.5 * a14.shift(1))
        oversold = (r3 <= r_th) | (r3.shift(1) <= r_th)
        reclaim = (df["close"] > df["open"]) & (df["close"] > df["low"] + 0.5 * (df["high"] - df["low"]))

        entry = eligible & stretched & oversold & reclaim
        exit_sig = df["close"] > (e20 + 0.8 * a14)

        stop_px = df["close"] - atr_stop * a14
        target_px = df["close"] + target_r * (df["close"] - stop_px)

        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": target_px,
                "trail_atr_mult": np.nan,
                "trail_activation_r": 0.0,
                "max_hold": 48,
                "atr": a14,
                "ema20": e20,
                "rsi3": r3,
                "btc_bull": btc_bull,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < 230:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.01
        e20 = float(row["ema20"]) if pd.notna(row["ema20"]) else close
        r3 = float(row["rsi3"]) if pd.notna(row["rsi3"]) else 50.0
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.5 * a14
        target_px = float(row["target_price"]) if pd.notna(row["target_price"]) else close + 2.0 * (close - stop_px)
        btc_bull = bool(row["btc_bull"])

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"شمعة ارتداد صاعدة بعد استنزاف بيعي (RSI3={r3:.0f}) على الساعة داخل اتجاه صاعد."
        elif bool(row["eligible"]) and r3 <= float(params["rsi_thresh"]) + 10:
            status = STATUS_NEAR
            reason = f"ضغط بيعي قوي على الساعة (RSI3={r3:.0f}) وبانتظار شمعة ارتداد."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "فوق EMA200 على الساعة مع نظام BTC إيجابي بانتظار تراجع استنزافي."
        elif not btc_bull:
            status = STATUS_INVALIDATED
            reason = "نظام BTC اليومي هابط (أسفل SMA100) — إيقاف ارتدادات الشراء على 1H."
        else:
            status = STATUS_INVALIDATED
            reason = "السعر دون EMA200 أو التقلب غير كافٍ لتغطية تكاليف 1H."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="1H",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"ارتداد أسفل {_fmt_price(e20 - 1.2 * a14)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"{_fmt_price(target_px)} ({float(params['target_r']):.1f}R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"ema20": e20, "rsi3": round(r3, 1), "btc_bull": btc_bull, "params": params},
        )


# ==============================================================================
# 9. CRYPTO SPOT (15m): Higher-TF Aligned Volume Impulse Breakout
# ==============================================================================
class CryptoMomentumImpulse15M(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="CR_MOM_IMPULSE_15M",
        name_ar="اختراق اندفاعي بفلتر الساعة (كريبتو 15m)",
        name_en="Crypto 15m Higher-TF Aligned Volume Impulse Breakout",
        market="crypto_spot",
        timeframe="15m",
        paradigm="trend_breakout",
        rationale_ar="اختبار عملي لقدرة الاختراقات الاندفاعية على فريم 15 دقيقة بوقف هيكلي واسع على تجاوز تكاليف 40 bps.",
        rules_ar="تأهل: BTC 1D > SMA100، ترتيب EMA32 > EMA96 > EMA288 على 15m وATR/Close ≥ 0.6%. دخول: اختراق قمة breakout_len بحجم ≥ 1.8x. خروج: وقف متحرك 3.0 ATR أو 96 شمعة (24 ساعة).",
        risk_rules_ar="وقف واسع atr_stop * ATR(14) لتقليل نسبة التكلفة إلى المخاطرة 1R.",
        regimes_ar="مناسبة: توسعات الزخم الحادة. ضعيفة: الضوضاء اللحظية وتآكل التكاليف.",
        param_grid={"breakout_len": [24, 48], "atr_stop": [3.0, 3.5, 4.0]},
        default_params={"breakout_len": 48, "atr_stop": 3.5},
        expected_hold_bars=32,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        blen = int(params["breakout_len"])
        atr_stop = float(params["atr_stop"])

        btc_1d_bull = (bench_df["close"] > sma(bench_df["close"], 100)).shift(1).fillna(False)
        btc_bull = btc_1d_bull.reindex(df.index, method="ffill").fillna(False)

        e32 = ema(df["close"], 32)
        e96 = ema(df["close"], 96)
        e288 = ema(df["close"], 288)
        a14 = atr(df, 14)
        hi = prior_rolling_max(df["high"], blen)
        vol_avg = sma(df["volume"], 20)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol / 96.0, 300)
        eligible = liq_ok & btc_bull & (e32 > e96) & (e96 > e288) & ((a14 / df["close"]) >= 0.006)
        entry = eligible & (df["close"] > hi) & (df["volume"] >= 1.8 * vol_avg)
        exit_sig = e32 < e96

        stop_px = df["close"] - atr_stop * a14
        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": np.nan,
                "trail_atr_mult": 3.0,
                "trail_activation_r": 1.0,
                "max_hold": 96,
                "atr": a14,
                "breakout_level": hi,
                "btc_bull": btc_bull,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < 320:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.006
        hi = float(row["breakout_level"]) if pd.notna(row["breakout_level"]) else close * 1.015
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 3.5 * a14
        ref_target = close + 3.0 * max(close - stop_px, 1e-9)
        dist_pct = (hi - close) / close
        btc_bull = bool(row["btc_bull"])

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = "اندفاع سعري بحجم مرتفع على 15m متوافق مع اتجاه الساعة ونظام BTC."
        elif bool(row["eligible"]) and 0.0 <= dist_pct <= 0.01:
            status = STATUS_NEAR
            reason = f"يبعد {dist_pct*100:.2f}% عن اختراق 15m ضمن ترتيب صاعد."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "الاتجاه الصاعد مكتمل على 15m وبانتظار اندفاع حجمي للاختراق."
        elif not btc_bull:
            status = STATUS_INVALIDATED
            reason = "نظام BTC اليومي هابط (أسفل SMA100) — امتناع عن صفقات 15m."
        else:
            status = STATUS_INVALIDATED
            reason = "التوافق الاتجاهي أو حد التقلب غير متحقق على 15m."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="15m",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق فوق {_fmt_price(hi)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"متحرك / مرجع {_fmt_price(ref_target)} (3.0R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"breakout_level": hi, "btc_bull": btc_bull, "params": params},
        )


# ==============================================================================
# 10. US EQUITIES (4H): Session-Block Relative-Strength Breakout
# ==============================================================================
class EquityTrendBreakout4H(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="EQ_TREND_BREAKOUT_4H",
        name_ar="اختراق زخم جلسات (أسهم 4H)",
        name_en="US Equity 4H Session-Block Trend Breakout",
        market="us_equities",
        timeframe="4h",
        paradigm="trend_breakout",
        rationale_ar="استغلال فريم 4 ساعات (كتلتان للجلسة النظامية) لالتقاط اختراقات الأسهم والصناديق القيادية أبكر من الإغلاق اليومي.",
        rules_ar="تأهل: SPY 1D > SMA200، الأصل > EMA100 وEMA20 > EMA100 وتفوق نسبي لـ 40 شمعة على SPY. دخول: إغلاق 4H فوق قمة breakout_len بحجم ≥ 1.1x. خروج: وقف متحرك 2.5 ATR أو كسر EMA50 أو 40 شمعة.",
        risk_rules_ar="مخاطرة 0.75% مع وقف atr_stop * ATR(14) وتكلفة تنفيذ لحظية 14 bps ذهابًا وإيابًا.",
        regimes_ar="مناسبة: الاتجاهات الصاعدة وتدوير القطاعات. غير مناسبة: التذبذب الحاد.",
        param_grid={"breakout_len": [16, 24], "atr_stop": [2.0, 2.5, 3.0]},
        default_params={"breakout_len": 24, "atr_stop": 2.5},
        expected_hold_bars=18,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        blen = int(params["breakout_len"])
        atr_stop = float(params["atr_stop"])

        spy_1d_bull = (bench_df["close"] > sma(bench_df["close"], 200)).shift(1).fillna(False)
        spy_bull = spy_1d_bull.reindex(df.index, method="ffill").fillna(False)
        spy_ret_1d = bench_df["close"].pct_change(20).shift(1).reindex(df.index, method="ffill")

        e20 = ema(df["close"], 20)
        e50 = ema(df["close"], 50)
        e100 = ema(df["close"], 100)
        a14 = atr(df, 14)
        ret40 = df["close"].pct_change(40)
        rs_pos = ret40 > spy_ret_1d
        hi = prior_rolling_max(df["high"], blen)
        vol_avg = sma(df["volume"], 20)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol / 2.0, 110)
        eligible = liq_ok & spy_bull & (df["close"] > e100) & (e20 > e100) & rs_pos
        entry = eligible & (df["close"] > hi) & (df["volume"] >= 1.1 * vol_avg)
        exit_sig = (df["close"] < e50) | (~spy_bull)

        stop_px = df["close"] - atr_stop * a14
        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": np.nan,
                "trail_atr_mult": 2.5,
                "trail_activation_r": 0.8,
                "max_hold": 40,
                "atr": a14,
                "breakout_level": hi,
                "rs_diff": ret40 - spy_ret_1d,
                "spy_bull": spy_bull,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < 120:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.015
        hi = float(row["breakout_level"]) if pd.notna(row["breakout_level"]) else close * 1.02
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.5 * a14
        ref_target = close + 3.0 * max(close - stop_px, 1e-9)
        dist_pct = (hi - close) / close
        rs_val = float(row["rs_diff"]) * 100.0 if pd.notna(row["rs_diff"]) else 0.0

        spy_c = float(bench_df["close"].iloc[-1])
        spy_s200 = float(sma(bench_df["close"], 200).iloc[-1])
        spy_bull = spy_c > spy_s200
        spy_near = (not spy_bull) and spy_s200 > 0 and ((spy_s200 - spy_c) / spy_s200 <= 0.02)
        e20_last = float(ema(df["close"], 20).iloc[-1])
        e100_last = float(ema(df["close"], 100).iloc[-1])
        struct_ok = (close > e100_last) and (e20_last > e100_last) and (rs_val > 0)

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"اختراق 4H فوق قمة {int(params['breakout_len'])} شمعة بتفوق نسبي +{rs_val:.1f}%."
        elif bool(row["eligible"]) and 0.0 <= dist_pct <= 0.02:
            status = STATUS_NEAR
            reason = f"قيادي على 4H (+{rs_val:.1f}%) ويبعد {dist_pct*100:.1f}% عن قمة الاختراق."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = f"اتجاه 4H صاعد وتفوق نسبي (+{rs_val:.1f}%) بانتظار الاختراق."
        elif spy_near and struct_ok:
            status = STATUS_WATCH
            reason = f"بنية 4H صاعدة (+{rs_val:.1f}%) وبانتظار استعادة SPY لمتوسط 200 يوم ({_fmt_price(spy_s200)})."
        elif not spy_bull:
            status = STATUS_INVALIDATED
            reason = f"نظام السوق دون التأهل: SPY ({_fmt_price(spy_c)}) أسفل SMA200 ({_fmt_price(spy_s200)})."
        else:
            status = STATUS_INVALIDATED
            reason = "غياب التفوق النسبي أو تراجع السعر دون EMA100 على 4H."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="4H",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق فوق {_fmt_price(hi)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"متحرك / مرجع {_fmt_price(ref_target)} (3.0R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"breakout_level": hi, "rs_diff_pct": round(rs_val, 2), "params": params},
        )


# ==============================================================================
# 11. US EQUITIES (1H): Institutional VWAP Pullback in Uptrend
# ==============================================================================
class EquityPullbackVWAP1H(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="EQ_PULLBACK_VWAP_1H",
        name_ar="ارتداد VWAP في اتجاه صاعد (أسهم 1H)",
        name_en="US Equity 1H Rolling-VWAP Pullback Continuation",
        market="us_equities",
        timeframe="1h",
        paradigm="pullback",
        rationale_ar="استغلال التراجعات اللحظية أسفل متوسط السعر المرجح بالحجم (VWAP) داخل اتجاه ساعة صاعد مع تنفيذ مؤسسي في الأسهم عالية السيولة.",
        rules_ar="تأهل: SPY 1D > SMA200، الأصل > EMA140 وEMA35 > EMA140 على 1H. دخول: RSI(3) ≤ العتبة أسفل VWAP(20) مع إغلاق داعم في النصف العلوي للشمعة. خروج: إغلاق فوق EMA14 أو هدف 2.0R أو 28 ساعة.",
        risk_rules_ar="وقف صارم atr_stop * ATR(14) ومخاطرة 0.75% للمركز الواحد.",
        regimes_ar="مناسبة: الأسواق الصاعدة والارتدادات المنظمة. ضعيفة: أيام الذعر الكلي.",
        param_grid={"rsi_thresh": [15, 25], "atr_stop": [2.0, 2.5, 3.0]},
        default_params={"rsi_thresh": 20, "atr_stop": 2.5},
        expected_hold_bars=12,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        r_th = float(params["rsi_thresh"])
        atr_stop = float(params["atr_stop"])

        spy_1d_bull = (bench_df["close"] > sma(bench_df["close"], 200)).shift(1).fillna(False)
        spy_bull = spy_1d_bull.reindex(df.index, method="ffill").fillna(False)

        e14 = ema(df["close"], 14)
        e35 = ema(df["close"], 35)
        e140 = ema(df["close"], 140)
        a14 = atr(df, 14)
        r3 = rsi(df["close"], 3)
        rvwap = rolling_vwap(df, 20)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol / 6.5, 160)
        eligible = liq_ok & spy_bull & (df["close"] > e140) & (e35 > e140)
        supportive = df["close"] >= df["low"] + 0.45 * (df["high"] - df["low"])
        entry = eligible & (r3 <= r_th) & (df["close"] < rvwap) & supportive
        exit_sig = df["close"] > e14

        stop_px = df["close"] - atr_stop * a14
        target_px = df["close"] + 2.0 * (df["close"] - stop_px)

        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": target_px,
                "trail_atr_mult": np.nan,
                "trail_activation_r": 0.0,
                "max_hold": 28,
                "atr": a14,
                "rvwap": rvwap,
                "rsi3": r3,
                "ema14": e14,
                "spy_bull": spy_bull,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < 170:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.008
        rvwap = float(row["rvwap"]) if pd.notna(row["rvwap"]) else close
        r3 = float(row["rsi3"]) if pd.notna(row["rsi3"]) else 50.0
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.5 * a14
        target_px = float(row["target_price"]) if pd.notna(row["target_price"]) else close + 2.0 * (close - stop_px)

        spy_c = float(bench_df["close"].iloc[-1])
        spy_s200 = float(sma(bench_df["close"], 200).iloc[-1])
        spy_bull = spy_c > spy_s200
        spy_near = (not spy_bull) and spy_s200 > 0 and ((spy_s200 - spy_c) / spy_s200 <= 0.02)
        e35_last = float(ema(df["close"], 35).iloc[-1])
        e140_last = float(ema(df["close"], 140).iloc[-1])
        struct_ok = (close > e140_last) and (e35_last > e140_last)

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = f"تشبع بيعي (RSI3={r3:.0f}) أسفل VWAP على الساعة مع إغلاق داعم داخل اتجاه صاعد."
        elif bool(row["eligible"]) and r3 <= float(params["rsi_thresh"]) + 12:
            status = STATUS_NEAR
            reason = f"تراجع قريب من منطقة VWAP على الساعة (RSI3={r3:.0f}) داخل اتجاه صاعد."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "الاتجاه الصاعد قائم على الساعة وبانتظار تراجع قصير أسفل VWAP."
        elif spy_near and struct_ok:
            status = STATUS_WATCH
            reason = f"بنية الساعة صاعدة وبانتظار استعادة SPY لمتوسط 200 يوم ({_fmt_price(spy_s200)})."
        elif not spy_bull:
            status = STATUS_INVALIDATED
            reason = f"نظام السوق دون التأهل: SPY ({_fmt_price(spy_c)}) أسفل SMA200 ({_fmt_price(spy_s200)})."
        else:
            status = STATUS_INVALIDATED
            reason = "السعر دون EMA140 أو غياب ترتيب الاتجاه الصاعد على الساعة."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="1H",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"أسفل VWAP ({_fmt_price(rvwap)}) مع RSI3 ≤ {int(params['rsi_thresh'])}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"{_fmt_price(target_px)} (2.0R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"rvwap": rvwap, "rsi3": round(r3, 1), "params": params},
        )


# ==============================================================================
# 12. US EQUITIES (15m): Session-VWAP Intraday Range Breakout (60d Data-Gated)
# ==============================================================================
class EquityORBMomentum15M(BaseStrategy):
    meta = StrategyMeta(
        strategy_id="EQ_ORB_MOMENTUM_15M",
        name_ar="اختراق زخم الجلسة (أسهم 15m)",
        name_en="US Equity 15m Session-VWAP Breakout (Data-Limited)",
        market="us_equities",
        timeframe="15m",
        paradigm="trend_breakout",
        rationale_ar="اختبار اختراق نطاق التجميع اللحظي فوق VWAP الجلسة على فريم 15m في الأسهم الأمريكية عالية السيولة (خاضع لقيد تغطية 60 يوم تداول في Yahoo).",
        rules_ar="تأهل: SPY 1D > SMA200، الأصل > EMA80 وفوق VWAP الجلسة وATR/Close ≥ 0.25%. دخول: إغلاق 15m فوق قمة breakout_len بحجم ≥ 1.5x. خروج: هدف 2.5R أو وقف متحرك 2.0 ATR أو 26 شمعة (يوم تداول).",
        risk_rules_ar="وقف atr_stop * ATR(14)؛ مقيد ببوابة تغطية OOS ≥ 180 يومًا لمنع الاعتماد على 60 يومًا فقط.",
        regimes_ar="تحتاج سجلًا تاريخيًا لحظيًا أوسع (سنتان+) قبل أي اعتماد.",
        param_grid={"breakout_len": [12, 20], "atr_stop": [2.0, 2.5, 3.0]},
        default_params={"breakout_len": 20, "atr_stop": 2.5},
        expected_hold_bars=12,
    )

    def generate_signals(self, df, bench_df, params, min_dollar_vol, min_history_bars):
        blen = int(params["breakout_len"])
        atr_stop = float(params["atr_stop"])

        spy_1d_bull = (bench_df["close"] > sma(bench_df["close"], 200)).shift(1).fillna(False)
        spy_bull = spy_1d_bull.reindex(df.index, method="ffill").fillna(False)

        e80 = ema(df["close"], 80)
        svwap = session_vwap(df)
        a14 = atr(df, 14)
        hi = prior_rolling_max(df["high"], blen)
        vol_avg = sma(df["volume"], 20)

        liq_ok = _base_liquidity_mask(df, min_dollar_vol / 26.0, 100)
        eligible = liq_ok & spy_bull & (df["close"] > e80) & (df["close"] > svwap) & ((a14 / df["close"]) >= 0.0025)
        entry = eligible & (df["close"] > hi) & (df["volume"] >= 1.5 * vol_avg)
        exit_sig = df["close"] < svwap

        stop_px = df["close"] - atr_stop * a14
        target_px = df["close"] + 2.5 * (df["close"] - stop_px)

        return pd.DataFrame(
            {
                "eligible": eligible.fillna(False),
                "entry_signal": entry.fillna(False),
                "exit_signal": exit_sig.fillna(False),
                "stop_price": stop_px,
                "target_price": target_px,
                "trail_atr_mult": 2.0,
                "trail_activation_r": 1.0,
                "max_hold": 26,
                "atr": a14,
                "breakout_level": hi,
                "svwap": svwap,
                "spy_bull": spy_bull,
            },
            index=df.index,
        )

    def evaluate_latest(self, symbol, df, bench_df, params, min_dollar_vol, min_history_bars):
        if len(df) < 120:
            return None
        sig = self.generate_signals(df, bench_df, params, min_dollar_vol, min_history_bars)
        row = sig.iloc[-1]
        bar = df.iloc[-1]
        close = float(bar["close"])
        a14 = float(row["atr"]) if pd.notna(row["atr"]) else close * 0.003
        hi = float(row["breakout_level"]) if pd.notna(row["breakout_level"]) else close * 1.01
        stop_px = float(row["stop_price"]) if pd.notna(row["stop_price"]) else close - 2.5 * a14
        target_px = float(row["target_price"]) if pd.notna(row["target_price"]) else close + 2.5 * (close - stop_px)
        dist_pct = (hi - close) / close

        if bool(row["entry_signal"]):
            status = STATUS_TRIGGERED
            reason = "اختراق لحظي على 15m فوق VWAP الجلسة مع توسع حجم التداول."
        elif bool(row["eligible"]) and 0.0 <= dist_pct <= 0.008:
            status = STATUS_NEAR
            reason = f"فوق VWAP الجلسة ويبعد {dist_pct*100:.2f}% عن قمة الاختراق اللحظي."
        elif bool(row["eligible"]):
            status = STATUS_WATCH
            reason = "فوق EMA80 وVWAP الجلسة بانتظار اختراق حجمي على 15m."
        else:
            status = STATUS_INVALIDATED
            reason = "الشرط الهيكلي أو نظام السوق دون التأهل على 15m."

        return RadarSignalSnapshot(
            symbol=symbol,
            market=self.meta.market,
            timeframe="15m",
            strategy_id=self.meta.strategy_id,
            strategy_name_ar=self.meta.name_ar,
            status=status,
            trigger_zone=f"إغلاق فوق {_fmt_price(hi)}",
            invalidation_level=stop_px,
            invalidation_text=f"{_fmt_price(stop_px)}",
            target_rr_text=f"{_fmt_price(target_px)} (2.5R)",
            short_reason=reason,
            closed_price=close,
            closed_bar_time_utc=df["close_time"].iloc[-1].isoformat(),
            atr_value=a14,
            details={"breakout_level": hi, "params": params},
        )


ALL_STRATEGIES: list[BaseStrategy] = [
    CryptoDonchianBreakout1D(),
    CryptoPullbackEMA1D(),
    CryptoVolSqueeze4H(),
    CryptoTrendEMA4H(),
    CryptoSweepMeanRev1H(),
    CryptoMomentumImpulse15M(),
    EquityRSBreakout1D(),
    EquityMeanRevUptrend1D(),
    EquityVCPBreakout1D(),
    EquityTrendBreakout4H(),
    EquityPullbackVWAP1H(),
    EquityORBMomentum15M(),
]

STRATEGY_BY_ID: dict[str, BaseStrategy] = {s.meta.strategy_id: s for s in ALL_STRATEGIES}

