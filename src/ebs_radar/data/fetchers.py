"""Documented real market data fetchers for Crypto Spot (Binance) and US Equities (Yahoo Finance).

Strict rules:
- Only closed candles are returned in historical OHLCV DataFrames (no lookahead / unclosed bars).
- Live/last spot prices are returned separately and explicitly marked as live.
- US Equities preserve split-adjusted OHLC alongside explicit ex-date cash dividends and split events.
"""

from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

BINANCE_BASE = "https://data-api.binance.vision"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) EBS-D-Radar/1.0"
US_EASTERN = ZoneInfo("America/New_York")


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def fetch_binance_klines(
    symbol: str,
    interval: str = "1d",
    start_date: str = "2019-01-01",
    end_dt: dt.datetime | None = None,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch closed spot OHLCV klines from Binance public data API.

    Returns (df, meta) where df has UTC DatetimeIndex (bar open time) and columns:
    open, high, low, close, volume, dollar_volume, dividend, split_ratio, close_time
    """
    sess = session or _session()
    now_utc = dt.datetime.now(dt.timezone.utc)
    end_utc = end_dt or now_utc
    start_ms = int(dt.datetime.fromisoformat(start_date).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    end_ms = int(end_utc.timestamp() * 1000)
    now_ms = int(now_utc.timestamp() * 1000)

    all_rows: list[list[Any]] = []
    cur_start = start_ms
    retries = 0

    while cur_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cur_start,
            "endTime": end_ms,
            "limit": 1000,
        }
        try:
            resp = sess.get(f"{BINANCE_BASE}/api/v3/klines", params=params, timeout=15)
            if resp.status_code == 400:
                return pd.DataFrame(), {
                    "symbol": symbol,
                    "market": "crypto_spot",
                    "timeframe": interval,
                    "source": "Binance Public Data API (data-api.binance.vision/api/v3/klines)",
                    "error": f"HTTP 400 (symbol unavailable or delisted): {resp.text[:160]}",
                    "fetched_at_utc": now_utc.isoformat(),
                }
            resp.raise_for_status()
            batch = resp.json()
            retries = 0
        except Exception as exc:
            retries += 1
            if retries >= 3:
                return pd.DataFrame(), {
                    "symbol": symbol,
                    "market": "crypto_spot",
                    "timeframe": interval,
                    "source": "Binance Public Data API (data-api.binance.vision/api/v3/klines)",
                    "error": str(exc),
                    "fetched_at_utc": now_utc.isoformat(),
                }
            time.sleep(0.6 * retries)
            continue

        if not batch:
            break
        all_rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        last_close_ms = int(batch[-1][6])
        if len(batch) < 1000 or last_close_ms >= end_ms:
            break
        cur_start = last_open_ms + 1

    if not all_rows:
        return pd.DataFrame(), {
            "symbol": symbol,
            "market": "crypto_spot",
            "timeframe": interval,
            "source": "Binance Public Data API (data-api.binance.vision/api/v3/klines)",
            "error": "No klines returned",
            "fetched_at_utc": now_utc.isoformat(),
        }

    records = []
    unclosed_dropped = 0
    for row in all_rows:
        open_ms = int(row[0])
        close_ms = int(row[6])
        # Strict closed-candle enforcement
        if close_ms >= now_ms:
            unclosed_dropped += 1
            continue
        q_vol = float(row[7])
        tb_q_vol = float(row[10]) if len(row) > 10 else 0.0
        records.append(
            {
                "timestamp": pd.to_datetime(open_ms, unit="ms", utc=True),
                "close_time": pd.to_datetime(close_ms, unit="ms", utc=True),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
                "dollar_volume": q_vol,
                "taker_buy_quote_vol": tb_q_vol,
                "taker_buy_ratio": (tb_q_vol / q_vol) if q_vol > 0 else 0.5,
                "dividend": 0.0,
                "split_ratio": 1.0,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df, {
            "symbol": symbol,
            "market": "crypto_spot",
            "timeframe": interval,
            "source": "Binance Public Data API (data-api.binance.vision/api/v3/klines)",
            "error": "Only unclosed candles returned",
            "fetched_at_utc": now_utc.isoformat(),
        }

    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
    meta = {
        "symbol": symbol,
        "market": "crypto_spot",
        "timeframe": interval,
        "source": "Binance Public Data API (data-api.binance.vision/api/v3/klines)",
        "fetched_at_utc": now_utc.isoformat(),
        "start_utc": df.index[0].isoformat(),
        "end_utc": df.index[-1].isoformat(),
        "last_close_time_utc": df["close_time"].iloc[-1].isoformat(),
        "bars": int(len(df)),
        "unclosed_dropped": unclosed_dropped,
        "dividends_count": 0,
        "splits_count": 0,
    }
    return df, meta


def fetch_yahoo_equities(
    symbol: str,
    start_date: str = "2019-01-01",
    end_dt: dt.datetime | None = None,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch daily split-adjusted OHLCV + cash dividend & split events from Yahoo Finance v8.

    Yahoo Chart API v8 returns split-adjusted open/high/low/close/volume (NOT dividend-adjusted)
    along with split-adjusted cash dividend amounts on ex-dividend dates. We keep split-adjusted
    OHLC for realistic execution/stops and track cash dividends explicitly for total-return accounting.
    """
    sess = session or _session()
    now_utc = dt.datetime.now(dt.timezone.utc)
    end_utc = end_dt or now_utc
    p1 = int(dt.datetime.fromisoformat(start_date).replace(tzinfo=dt.timezone.utc).timestamp())
    p2 = int(end_utc.timestamp())

    params = {
        "period1": p1,
        "period2": p2,
        "interval": "1d",
        "events": "div,splits",
        "includeAdjustedClose": "true",
    }

    last_err = None
    data = None
    for attempt in range(3):
        try:
            resp = sess.get(YAHOO_CHART_URL.format(symbol=symbol), params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.5 * (attempt + 1))

    if data is None or not data.get("chart", {}).get("result"):
        return pd.DataFrame(), {
            "symbol": symbol,
            "market": "us_equities",
            "timeframe": "1d",
            "source": "Yahoo Finance Chart API v8 (query1.finance.yahoo.com)",
            "error": last_err or str(data.get("chart", {}).get("error")),
            "fetched_at_utc": now_utc.isoformat(),
        }

    result = data["chart"]["result"][0]
    meta_raw = result.get("meta", {})
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    adjclose_list = (result.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose") or []
    events = result.get("events", {}) or {}
    div_events = events.get("dividends", {}) or {}
    split_events = events.get("splits", {}) or {}

    if not timestamps:
        return pd.DataFrame(), {
            "symbol": symbol,
            "market": "us_equities",
            "timeframe": "1d",
            "source": "Yahoo Finance Chart API v8 (query1.finance.yahoo.com)",
            "error": "Empty timestamp array",
            "fetched_at_utc": now_utc.isoformat(),
        }

    # Map calendar date (YYYY-MM-DD in US/Eastern) to dividend amount and split ratio
    div_by_date: dict[str, float] = {}
    for _, ev in div_events.items():
        d_str = dt.datetime.fromtimestamp(int(ev["date"]), US_EASTERN).strftime("%Y-%m-%d")
        div_by_date[d_str] = div_by_date.get(d_str, 0.0) + float(ev.get("amount", 0.0))

    split_by_date: dict[str, float] = {}
    for _, ev in split_events.items():
        d_str = dt.datetime.fromtimestamp(int(ev["date"]), US_EASTERN).strftime("%Y-%m-%d")
        num = float(ev.get("numerator", 1.0))
        den = float(ev.get("denominator", 1.0))
        if den > 0:
            split_by_date[d_str] = num / den

    now_et = now_utc.astimezone(US_EASTERN)
    today_et_str = now_et.strftime("%Y-%m-%d")
    market_closed_today = (now_et.hour > 16) or (now_et.hour == 16 and now_et.minute >= 10)

    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    vols = quote.get("volume") or []

    records = []
    unclosed_dropped = 0
    for i, ts in enumerate(timestamps):
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        l = lows[i] if i < len(lows) else None
        c = closes[i] if i < len(closes) else None
        v = vols[i] if i < len(vols) else None
        ac = adjclose_list[i] if i < len(adjclose_list) else c
        if any(x is None or (isinstance(x, float) and np.isnan(x)) for x in (o, h, l, c)):
            continue
        bar_et = dt.datetime.fromtimestamp(int(ts), US_EASTERN)
        d_str = bar_et.strftime("%Y-%m-%d")
        # Strict closed-candle enforcement for US session
        if d_str == today_et_str and not market_closed_today:
            unclosed_dropped += 1
            continue
        # Normalize daily bar timestamp to midnight UTC of trading date, close_time = 16:00 ET in UTC
        bar_ts_utc = pd.Timestamp(d_str, tz="UTC")
        close_et = dt.datetime.fromisoformat(f"{d_str}T16:00:00").replace(tzinfo=US_EASTERN)
        close_utc = pd.Timestamp(close_et.astimezone(dt.timezone.utc))
        vol_val = float(v) if v is not None and not np.isnan(v) else 0.0
        records.append(
            {
                "timestamp": bar_ts_utc,
                "close_time": close_utc,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "adj_close": float(ac) if ac is not None else float(c),
                "volume": vol_val,
                "dollar_volume": float(c) * vol_val,
                "dividend": float(div_by_date.get(d_str, 0.0)),
                "split_ratio": float(split_by_date.get(d_str, 1.0)),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df, {
            "symbol": symbol,
            "market": "us_equities",
            "timeframe": "1d",
            "source": "Yahoo Finance Chart API v8 (query1.finance.yahoo.com)",
            "error": "No valid closed bars after filtering",
            "fetched_at_utc": now_utc.isoformat(),
        }

    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
    meta = {
        "symbol": symbol,
        "market": "us_equities",
        "timeframe": "1d",
        "source": "Yahoo Finance Chart API v8 (query1.finance.yahoo.com)",
        "fetched_at_utc": now_utc.isoformat(),
        "start_utc": df.index[0].isoformat(),
        "end_utc": df.index[-1].isoformat(),
        "last_close_time_utc": df["close_time"].iloc[-1].isoformat(),
        "bars": int(len(df)),
        "unclosed_dropped": unclosed_dropped,
        "dividends_count": int((df["dividend"] > 0).sum()),
        "splits_count": int((df["split_ratio"] != 1.0).sum()),
        "live_price": meta_raw.get("regularMarketPrice"),
        "live_price_time_utc": (
            dt.datetime.fromtimestamp(int(meta_raw["regularMarketTime"]), dt.timezone.utc).isoformat()
            if meta_raw.get("regularMarketTime")
            else None
        ),
    }
    return df, meta


def fetch_yahoo_equities_intraday(
    symbol: str,
    timeframe: str = "1h",
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch closed intraday bars for US equities from Yahoo Finance v8 (`1h` -> 730d, `15m` -> 60d).

    Note: Yahoo Finance free API retains up to ~730 trading days for 60m and 60 trading days for 15m.
    """
    sess = session or _session()
    now_utc = dt.datetime.now(dt.timezone.utc)
    tf = timeframe.lower()
    if tf == "1h":
        y_iv, y_rng, bar_dur = "60m", "730d", pd.Timedelta(hours=1)
    elif tf == "15m":
        y_iv, y_rng, bar_dur = "15m", "60d", pd.Timedelta(minutes=15)
    else:
        raise ValueError(f"Unsupported Yahoo intraday timeframe: {timeframe}")

    params = {"interval": y_iv, "range": y_rng, "includePrePost": "false"}
    data = None
    last_err = None
    for attempt in range(3):
        try:
            resp = sess.get(YAHOO_CHART_URL.format(symbol=symbol), params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.5 * (attempt + 1))

    if data is None or not data.get("chart", {}).get("result"):
        return pd.DataFrame(), {
            "symbol": symbol,
            "market": "us_equities",
            "timeframe": tf,
            "source": f"Yahoo Finance Chart API v8 ({y_iv}, range={y_rng})",
            "error": last_err or "Empty chart result",
            "fetched_at_utc": now_utc.isoformat(),
        }

    result = data["chart"]["result"][0]
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    vols = quote.get("volume") or []

    records = []
    unclosed_dropped = 0
    for i, ts in enumerate(timestamps):
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        l = lows[i] if i < len(lows) else None
        c = closes[i] if i < len(closes) else None
        v = vols[i] if i < len(vols) else None
        if any(x is None or (isinstance(x, float) and np.isnan(x)) for x in (o, h, l, c)):
            continue
        open_ts = pd.to_datetime(int(ts), unit="s", utc=True)
        # Regular US session bar closes at min(open + bar_dur, 16:00 ET)
        bar_et = open_ts.to_pydatetime().astimezone(US_EASTERN)
        close_et_cap = bar_et.replace(hour=16, minute=0, second=0, microsecond=0)
        close_ts_cand = open_ts + bar_dur
        close_ts = min(close_ts_cand, pd.Timestamp(close_et_cap.astimezone(dt.timezone.utc)))
        if close_ts.to_pydatetime() > now_utc:
            unclosed_dropped += 1
            continue
        vol_val = float(v) if v is not None and not np.isnan(v) else 0.0
        records.append(
            {
                "timestamp": open_ts,
                "close_time": close_ts,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": vol_val,
                "dollar_volume": float(c) * vol_val,
                "dividend": 0.0,
                "split_ratio": 1.0,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df, {
            "symbol": symbol,
            "market": "us_equities",
            "timeframe": tf,
            "source": f"Yahoo Finance Chart API v8 ({y_iv}, range={y_rng})",
            "error": "No closed intraday bars",
            "fetched_at_utc": now_utc.isoformat(),
        }

    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
    meta = {
        "symbol": symbol,
        "market": "us_equities",
        "timeframe": tf,
        "source": f"Yahoo Finance Chart API v8 ({y_iv}, range={y_rng})",
        "fetched_at_utc": now_utc.isoformat(),
        "start_utc": df.index[0].isoformat(),
        "end_utc": df.index[-1].isoformat(),
        "last_close_time_utc": df["close_time"].iloc[-1].isoformat(),
        "bars": int(len(df)),
        "unclosed_dropped": unclosed_dropped,
        "dividends_count": 0,
        "splits_count": 0,
    }
    return df, meta


def resample_us_equities_1h_to_4h(df_1h: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Causally build US Equities regular-session 4H bars from closed 1H bars.

    Each regular trading day (09:30-16:00 ET) is partitioned into two clean non-overlapping blocks:
      - Block 0 (Morning 4H):   09:30–13:30 ET (first 4 hourly bars)
      - Block 1 (Afternoon):    13:30–16:00 ET (remaining hourly bars up to 16:00 ET close)
    Never mixes bars across trading sessions or days.
    """
    now_utc = dt.datetime.now(dt.timezone.utc)
    if df_1h is None or df_1h.empty:
        return pd.DataFrame(), {
            "symbol": symbol,
            "market": "us_equities",
            "timeframe": "4h",
            "source": "Resampled from Yahoo Finance 60m regular-session bars",
            "error": "Empty 1h source",
            "fetched_at_utc": now_utc.isoformat(),
        }

    tmp = df_1h.copy()
    et_idx = tmp.index.tz_convert(US_EASTERN)
    tmp["_day"] = et_idx.strftime("%Y-%m-%d")
    # 09:30, 10:30, 11:30, 12:30 -> block 0; 13:30, 14:30, 15:30 -> block 1
    tmp["_blk"] = np.where((et_idx.hour < 13) | ((et_idx.hour == 13) & (et_idx.minute < 30)), 0, 1)

    records = []
    for (_, _), grp in tmp.groupby(["_day", "_blk"], sort=True):
        if grp.empty:
            continue
        records.append(
            {
                "timestamp": grp.index[0],
                "close_time": grp["close_time"].iloc[-1],
                "open": float(grp["open"].iloc[0]),
                "high": float(grp["high"].max()),
                "low": float(grp["low"].min()),
                "close": float(grp["close"].iloc[-1]),
                "volume": float(grp["volume"].sum()),
                "dollar_volume": float(grp["dollar_volume"].sum()),
                "dividend": float(grp["dividend"].sum()),
                "split_ratio": 1.0,
            }
        )

    out = pd.DataFrame(records).sort_values("timestamp").set_index("timestamp")
    meta = {
        "symbol": symbol,
        "market": "us_equities",
        "timeframe": "4h",
        "source": "Resampled from Yahoo Finance 60m regular-session bars (09:30-13:30 / 13:30-16:00 ET)",
        "fetched_at_utc": now_utc.isoformat(),
        "start_utc": out.index[0].isoformat(),
        "end_utc": out.index[-1].isoformat(),
        "last_close_time_utc": out["close_time"].iloc[-1].isoformat(),
        "bars": int(len(out)),
        "unclosed_dropped": 0,
        "dividends_count": 0,
        "splits_count": 0,
    }
    return out, meta


def fetch_live_crypto_prices(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch live spot ticker prices from Binance public API (explicitly distinct from closed candles)."""
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    out: dict[str, dict[str, Any]] = {}
    try:
        resp = _session().get(f"{BINANCE_BASE}/api/v3/ticker/price", timeout=10)
        resp.raise_for_status()
        sym_set = set(symbols)
        for item in resp.json():
            sym = item.get("symbol")
            if sym in sym_set:
                out[sym] = {
                    "price": float(item["price"]),
                    "timestamp_utc": now_utc,
                    "source": "Binance Live Spot Ticker",
                }
    except Exception:
        pass
    return out


def fetch_live_equity_prices(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch latest quote price for US equities from Yahoo Finance (distinct from closed candles)."""
    out: dict[str, dict[str, Any]] = {}

    def _one(sym: str) -> tuple[str, dict[str, Any] | None]:
        try:
            resp = _session().get(
                YAHOO_CHART_URL.format(symbol=sym),
                params={"range": "5d", "interval": "1d"},
                timeout=8,
            )
            resp.raise_for_status()
            res = resp.json()["chart"]["result"][0]
            meta = res.get("meta", {})
            px = meta.get("regularMarketPrice")
            ts = meta.get("regularMarketTime")
            if px is not None:
                return sym, {
                    "price": float(px),
                    "timestamp_utc": (
                        dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).isoformat()
                        if ts
                        else dt.datetime.now(dt.timezone.utc).isoformat()
                    ),
                    "source": "Yahoo Finance Regular Market Quote",
                }
        except Exception:
            pass
        return sym, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(_one, s) for s in symbols]):
            sym, info = fut.result()
            if info:
                out[sym] = info
    return out
