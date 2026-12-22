"""Central configuration loader for EBS-D Radar."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DATA_CACHE_DIR = PROJECT_ROOT / "data_cache"
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"
PAPER_DB_PATH = PROJECT_ROOT / "data_cache" / "paper_trading.sqlite3"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else Path(os.environ.get("EBS_RADAR_CONFIG", DEFAULT_CONFIG_PATH))
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs() -> None:
    DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)


def get_side_cost_bps(
    config: dict[str, Any], market: str, multiplier: float = 1.0, timeframe: str = "1d"
) -> float:
    """Return total one-way execution cost in basis points (fee + half-spread + slippage)."""
    mcfg = config["costs"][market]
    tf = timeframe.lower()
    if tf in ("1h", "15m") and "intraday_fee_bps" in mcfg:
        base = (
            float(mcfg["intraday_fee_bps"])
            + float(mcfg["intraday_half_spread_bps"])
            + float(mcfg["intraday_slippage_bps"])
        )
    elif tf == "4h" and market == "us_equities" and "intraday_fee_bps" in mcfg:
        base = (
            float(mcfg["intraday_fee_bps"])
            + float(mcfg["intraday_half_spread_bps"])
            + float(mcfg["intraday_slippage_bps"])
        )
    else:
        base = float(mcfg["fee_bps"]) + float(mcfg["half_spread_bps"]) + float(mcfg["slippage_bps"])
    return base * float(multiplier)


def get_split_spec(config: dict[str, Any], market: str, timeframe: str) -> dict[str, Any]:
    key = f"{market}:{timeframe.lower()}"
    by_mt = config.get("splits", {}).get("by_market_timeframe", {})
    if key in by_mt:
        return by_mt[key]
    sp = config["splits"]
    return {
        "fetch_start": sp["history_start"],
        "dev_start": sp["dev_start"],
        "dev_end": sp["dev_end"],
        "wf_start": sp["wf_start"],
        "wf_end": sp["wf_end"],
        "holdout_start": sp["holdout_start"],
        "embargo_days": int(sp.get("embargo_bars_1d", 20)),
        "wf_folds": int(sp.get("wf_folds", 4)),
    }
