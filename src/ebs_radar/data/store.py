"""Local data cache & provenance manager for reproducible multi-timeframe research and fast radar scans."""

from __future__ import annotations

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from ebs_radar.config import DATA_CACHE_DIR, REPORTS_DIR, ensure_dirs, get_split_spec
from ebs_radar.data.fetchers import (
    fetch_binance_klines,
    fetch_yahoo_equities,
    fetch_yahoo_equities_intraday,
    resample_us_equities_1h_to_4h,
)
from ebs_radar.data.validator import sanitize_ohlcv, validate_series

ALL_MARKET_TIMEFRAMES: list[tuple[str, str]] = [
    ("crypto_spot", "1d"),
    ("crypto_spot", "4h"),
    ("crypto_spot", "1h"),
    ("crypto_spot", "15m"),
    ("us_equities", "1d"),
    ("us_equities", "4h"),
    ("us_equities", "1h"),
    ("us_equities", "15m"),
]


def _csv_path(market: str, timeframe: str, symbol: str) -> Path:
    d = DATA_CACHE_DIR / market / timeframe.lower()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{symbol}.csv"


def _meta_path() -> Path:
    return DATA_CACHE_DIR / "metadata.json"


def load_metadata() -> dict[str, Any]:
    p = _meta_path()
    if not p.exists():
        return {"updated_at_utc": None, "series": {}, "audit": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def save_metadata(meta: dict[str, Any]) -> None:
    ensure_dirs()
    _meta_path().write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORTS_DIR / "data_audit.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def save_series(market: str, timeframe: str, symbol: str, df: pd.DataFrame) -> None:
    path = _csv_path(market, timeframe, symbol)
    df.to_csv(path, index=True)


def load_series(market: str, timeframe: str, symbol: str) -> pd.DataFrame | None:
    path = _csv_path(market, timeframe, symbol)
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    if "close_time" in df.columns:
        df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
    return df


def get_symbols_for_market_tf(config: dict[str, Any], market: str, timeframe: str) -> list[str]:
    ucfg = config["universe"][market]
    tf = timeframe.lower()
    if market == "crypto_spot":
        key = f"symbols_{tf}"
        return list(ucfg.get(key, ucfg["symbols_1d"]))
    if tf == "1d":
        return list(ucfg["etfs"]) + list(ucfg["stocks"])
    return list(ucfg.get("intraday_symbols", ucfg["etfs"]))


def load_market_dataset(
    config: dict[str, Any], market: str, timeframe: str
) -> dict[str, pd.DataFrame]:
    """Load all cached, validated series for a market/timeframe pair."""
    symbols = get_symbols_for_market_tf(config, market, timeframe)
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = load_series(market, timeframe, sym)
        if df is not None and not df.empty:
            out[sym] = df
    return out


def load_all_datasets(config: dict[str, Any]) -> dict[tuple[str, str], dict[str, pd.DataFrame]]:
    return {
        (mkt, tf): load_market_dataset(config, mkt, tf)
        for mkt, tf in ALL_MARKET_TIMEFRAMES
    }


def refresh_all_data(
    config: dict[str, Any],
    max_workers: int = 8,
    timeframes_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Fetch, validate, sanitize, and cache all configured market series across 1D, 4H, 1H, and 15m."""
    ensure_dirs()
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    existing_meta = load_metadata() if timeframes_filter else {}
    meta: dict[str, Any] = {
        "updated_at_utc": now_utc,
        "sources": {
            "crypto_spot": "Binance Public Spot Market Data API (data-api.binance.vision/api/v3/klines — 1D, 4H, 1H, 15m)",
            "us_equities": "Yahoo Finance Chart API v8 (1D split-adjusted OHLC + cash dividends; 1H 730d; 4H resampled from regular-session 1H; 15m capped at 60 trading days by Yahoo API)",
        },
        "series": dict(existing_meta.get("series", {})) if timeframes_filter else {},
        "audit": dict(existing_meta.get("audit", {})) if timeframes_filter else {},
        "summary": {},
    }

    fetch_tasks: list[tuple[str, str, str, str]] = []  # (market, tf, sym, start_date)
    for mkt, tf in ALL_MARKET_TIMEFRAMES:
        if timeframes_filter and tf not in timeframes_filter:
            continue
        if mkt == "us_equities" and tf == "4h":
            # Built deterministically from us_equities:1h after fetching
            continue
        sp = get_split_spec(config, mkt, tf)
        for sym in get_symbols_for_market_tf(config, mkt, tf):
            fetch_tasks.append((mkt, tf, sym, sp["fetch_start"]))

    fetched_dfs: dict[str, pd.DataFrame] = {}

    def _run_one(market: str, tf: str, sym: str, start_date: str) -> tuple[str, pd.DataFrame, dict[str, Any]]:
        key = f"{market}:{tf}:{sym}"
        if market == "crypto_spot":
            df, m = fetch_binance_klines(sym, interval=tf, start_date=start_date)
        elif tf == "1d":
            df, m = fetch_yahoo_equities(sym, start_date=start_date)
        else:
            df, m = fetch_yahoo_equities_intraday(sym, timeframe=tf)
        return key, df, m

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, m, tf, s, sd) for m, tf, s, sd in fetch_tasks]
        for fut in as_completed(futs):
            key, df, m = fut.result()
            meta["series"][key] = m
            if not df.empty:
                fetched_dfs[key] = df

    # Build US Equities 4H causally from freshly fetched (or cached) 1H bars
    if not timeframes_filter or "4h" in timeframes_filter or "1h" in timeframes_filter:
        for sym in get_symbols_for_market_tf(config, "us_equities", "4h"):
            k1 = f"us_equities:1h:{sym}"
            df_1h = fetched_dfs.get(k1)
            if df_1h is None:
                df_1h = load_series("us_equities", "1h", sym)
            if df_1h is not None and not df_1h.empty:
                df_4h, m_4h = resample_us_equities_1h_to_4h(df_1h, sym)
                k4 = f"us_equities:4h:{sym}"
                meta["series"][k4] = m_4h
                if not df_4h.empty:
                    fetched_dfs[k4] = df_4h

    spy_df = fetched_dfs.get("us_equities:1d:SPY")
    if spy_df is None:
        spy_df = load_series("us_equities", "1d", "SPY")
    spy_idx = spy_df.index if spy_df is not None else None

    for key, raw_df in fetched_dfs.items():
        mkt, tf, sym = key.split(":")
        min_dv = float(config["universe"][mkt]["min_median_dollar_vol_20d"])
        if mkt == "crypto_spot":
            stale_h = float(
                config["freshness"]["crypto_stale_hours"]
                if tf == "1d"
                else config["freshness"].get("crypto_intraday_stale_hours", 8)
            )
        else:
            stale_h = float(config["freshness"]["equities_stale_hours"])

        audit = validate_series(
            raw_df,
            symbol=sym,
            market=mkt,
            timeframe=tf,
            min_median_dollar_vol=min_dv,
            benchmark_index=spy_idx if (mkt == "us_equities" and tf == "1d") else None,
            stale_hours=stale_h,
        )
        meta["audit"][key] = audit
        if raw_df is not None and not raw_df.empty and audit["status"] != "FAILED":
            clean_df = sanitize_ohlcv(raw_df)
            save_series(mkt, tf, sym, clean_df)

    # Record failed fetches that returned empty DataFrames
    for mkt, tf, sym, _ in fetch_tasks:
        key = f"{mkt}:{tf}:{sym}"
        if key not in fetched_dfs:
            meta["audit"][key] = validate_series(
                pd.DataFrame(), sym, mkt, tf, float(config["universe"][mkt]["min_median_dollar_vol_20d"])
            )

    all_audits = meta["audit"]
    meta["summary"] = {
        "total_series": len(all_audits),
        "ok": sum(1 for a in all_audits.values() if a["status"] == "OK"),
        "warning": sum(1 for a in all_audits.values() if a["status"] == "WARNING"),
        "failed": sum(1 for a in all_audits.values() if a["status"] == "FAILED"),
        "by_market_timeframe": {
            f"{m}:{t}": sum(
                1 for k, a in all_audits.items() if k.startswith(f"{m}:{t}:") and a["status"] != "FAILED"
            )
            for m, t in ALL_MARKET_TIMEFRAMES
        },
    }
    save_metadata(meta)
    return meta
