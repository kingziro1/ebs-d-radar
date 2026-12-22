"""Base strategy interface, parameter grid schema, and radar state contracts."""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

# Exact four Radar statuses permitted by specification
STATUS_WATCH = "مراقبة"
STATUS_NEAR = "اقترب من التفعيل"
STATUS_TRIGGERED = "تحقق الشرط"
STATUS_INVALIDATED = "أُبطلت الفكرة"


@dataclass(frozen=True)
class StrategyMeta:
    strategy_id: str
    name_ar: str
    name_en: str
    market: str               # "crypto_spot" or "us_equities"
    timeframe: str            # "1d" or "4h"
    paradigm: str             # e.g., "trend_breakout", "pullback", "vol_squeeze", "mean_reversion"
    rationale_ar: str
    rules_ar: str
    risk_rules_ar: str
    regimes_ar: str
    param_grid: dict[str, list[Any]]
    default_params: dict[str, Any]
    expected_hold_bars: int

    def iter_param_combos(self) -> list[dict[str, Any]]:
        keys = list(self.param_grid.keys())
        vals = [self.param_grid[k] for k in keys]
        return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


@dataclass
class RadarSignalSnapshot:
    symbol: str
    market: str
    timeframe: str
    strategy_id: str
    strategy_name_ar: str
    status: str
    trigger_zone: str
    invalidation_level: float | None
    invalidation_text: str
    target_rr_text: str
    short_reason: str
    closed_price: float
    closed_bar_time_utc: str
    atr_value: float
    details: dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    meta: StrategyMeta

    @abstractmethod
    def generate_signals(
        self,
        df: pd.DataFrame,
        bench_df: pd.DataFrame,
        params: dict[str, Any],
        min_dollar_vol: float,
        min_history_bars: int,
    ) -> pd.DataFrame:
        """Return causal signal DataFrame aligned to df.index.

        Required columns:
        - eligible (bool)
        - entry_signal (bool)
        - exit_signal (bool)
        - stop_price (float, reference initial stop at bar t close)
        - target_price (float or NaN)
        - trail_atr_mult (float or NaN)
        - trail_activation_r (float, default 0.0)
        - max_hold (int)
        - atr (float)
        """

    @abstractmethod
    def evaluate_latest(
        self,
        symbol: str,
        df: pd.DataFrame,
        bench_df: pd.DataFrame,
        params: dict[str, Any],
        min_dollar_vol: float,
        min_history_bars: int,
    ) -> RadarSignalSnapshot | None:
        """Evaluate the latest CLOSED candle for live Radar display."""
