"""Immutable append-only Signal Ledger, Paper Trading Tracker, and Automatic Degradation Kill-Switch.

Guarantees:
- Every issued signal is logged permanently in SQLite without retroactive editing (DB trigger blocks UPDATE/DELETE on signal_log).
- Paper trades are evaluated causally against subsequent closed bars (or marked-to-market on latest closed bar).
- Compares live Paper Trading results directly against historical OOS benchmarks.
- Automatically halts signal issuance for any strategy triggering pre-defined degradation criteria.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ebs_radar.config import PAPER_DB_PATH, ensure_dirs, get_side_cost_bps
from ebs_radar.data.store import load_series
from ebs_radar.strategies.base import STATUS_TRIGGERED


class PaperTradingTracker:
    def __init__(self, db_path: Path | str = PAPER_DB_PATH) -> None:
        ensure_dirs()
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS signals_log (
                    signal_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedup_key TEXT UNIQUE NOT NULL,
                    issued_at_utc TEXT NOT NULL,
                    closed_bar_time_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    market TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    strategy_name_ar TEXT NOT NULL,
                    status_at_issue TEXT NOT NULL,
                    closed_price REAL NOT NULL,
                    invalidation_level REAL NOT NULL,
                    target_rr_text TEXT NOT NULL,
                    short_reason TEXT NOT NULL,
                    oos_expectancy_r REAL NOT NULL
                );

                -- Enforce immutability: prevent retroactive edits or deletion of historical signals
                CREATE TRIGGER IF NOT EXISTS prevent_signals_update
                BEFORE UPDATE ON signals_log
                BEGIN
                    SELECT RAISE(ABORT, 'signals_log is append-only; retroactive modification is forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS prevent_signals_delete
                BEFORE DELETE ON signals_log
                BEGIN
                    SELECT RAISE(ABORT, 'signals_log is append-only; deletion is forbidden');
                END;

                CREATE TABLE IF NOT EXISTS paper_trades (
                    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id INTEGER UNIQUE NOT NULL,
                    symbol TEXT NOT NULL,
                    market TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    state TEXT NOT NULL,             -- PENDING_OPEN, OPEN, CLOSED
                    entry_time_utc TEXT,
                    entry_price REAL,
                    stop_level REAL NOT NULL,
                    target_level REAL,
                    risk_per_share REAL,
                    shares REAL,
                    risk_usd REAL NOT NULL,
                    exit_time_utc TEXT,
                    exit_price REAL,
                    exit_reason TEXT,
                    r_multiple REAL,
                    pnl_usd REAL,
                    last_marked_price REAL,
                    last_marked_r REAL,
                    updated_at_utc TEXT NOT NULL,
                    FOREIGN KEY(signal_id) REFERENCES signals_log(signal_id)
                );

                CREATE TABLE IF NOT EXISTS strategy_kill_switches (
                    strategy_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,            -- ACTIVE or HALTED
                    reason_ar TEXT,
                    triggered_at_utc TEXT,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )

    def get_halted_strategies(self) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT strategy_id FROM strategy_kill_switches WHERE status = 'HALTED'"
            ).fetchall()
            return {r["strategy_id"] for r in rows}

    def get_open_symbols(self) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT symbol FROM paper_trades WHERE state IN ('PENDING_OPEN', 'OPEN')"
            ).fetchall()
            return {r["symbol"] for r in rows}

    def record_triggered_signals(
        self,
        radar_payload: dict[str, Any],
        config: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Append any newly triggered closed-bar signals into immutable signals_log and create pending paper trades."""
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        halted = self.get_halted_strategies()
        open_syms = self.get_open_symbols()
        init_cap = float(config["portfolio"]["initial_capital_usd"])
        risk_usd = init_cap * float(config["portfolio"]["risk_per_trade_pct"])
        max_open = int(config["portfolio"]["max_open_positions"])
        newly_logged: list[dict[str, Any]] = []

        with self._connect() as conn:
            open_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM paper_trades WHERE state IN ('PENDING_OPEN', 'OPEN')"
            ).fetchone()["c"]

            for row in radar_payload.get("rows", []):
                if row["status"] != STATUS_TRIGGERED:
                    continue
                sid = row["primary_strategy_id"]
                if sid in halted:
                    continue

                dedup_key = f"{sid}|{row['symbol']}|{row['closed_bar_time_utc']}"
                existing = conn.execute(
                    "SELECT signal_id FROM signals_log WHERE dedup_key = ?", (dedup_key,)
                ).fetchone()
                if existing:
                    continue

                inv = float(row["invalidation_level"] or (row["closed_price"] * 0.95))
                cur = conn.execute(
                    """
                    INSERT INTO signals_log (
                        dedup_key, issued_at_utc, closed_bar_time_utc, symbol, market, timeframe,
                        strategy_id, strategy_name_ar, status_at_issue, closed_price,
                        invalidation_level, target_rr_text, short_reason, oos_expectancy_r
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dedup_key,
                        now_utc,
                        row["closed_bar_time_utc"],
                        row["symbol"],
                        row["market"],
                        row["timeframe"],
                        sid,
                        row["strategy"],
                        row["status"],
                        float(row["closed_price"]),
                        inv,
                        row["target_rr"],
                        row["short_reason"],
                        float(row["oos_summary"]["expectancy_r"]),
                    ),
                )
                sig_id = cur.lastrowid
                newly_logged.append({"signal_id": sig_id, "symbol": row["symbol"], "strategy_id": sid})

                # Open paper trade only if portfolio limits allow and symbol not already open
                if row["symbol"] not in open_syms and open_cnt < max_open:
                    risk_per_sh = max(float(row["closed_price"]) - inv, 1e-6)
                    target_px = float(row["closed_price"]) + 2.5 * risk_per_sh
                    conn.execute(
                        """
                        INSERT INTO paper_trades (
                            signal_id, symbol, market, timeframe, strategy_id, state,
                            stop_level, target_level, risk_per_share, risk_usd,
                            last_marked_price, last_marked_r, updated_at_utc
                        ) VALUES (?, ?, ?, ?, ?, 'PENDING_OPEN', ?, ?, ?, ?, ?, 0.0, ?)
                        """,
                        (
                            sig_id,
                            row["symbol"],
                            row["market"],
                            row["timeframe"],
                            sid,
                            inv,
                            target_px,
                            risk_per_sh,
                            risk_usd,
                            float(row["closed_price"]),
                            now_utc,
                        ),
                    )
                    open_syms.add(row["symbol"])
                    open_cnt += 1

        return newly_logged

    def update_paper_positions(self, config: dict[str, Any]) -> dict[str, int]:
        """Advance PENDING_OPEN and OPEN paper trades using newly closed market bars (strictly causal)."""
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        filled = 0
        closed = 0
        marked = 0

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT pt.*, sl.closed_bar_time_utc AS sig_bar_close
                FROM paper_trades pt
                JOIN signals_log sl ON pt.signal_id = sl.signal_id
                WHERE pt.state IN ('PENDING_OPEN', 'OPEN')
                """
            ).fetchall()

            for pt in rows:
                df = load_series(pt["market"], pt["timeframe"].lower(), pt["symbol"])
                if df is None or df.empty:
                    continue
                sig_close_ts = pd.Timestamp(pt["sig_bar_close"])
                if sig_close_ts.tzinfo is None:
                    sig_close_ts = sig_close_ts.tz_localize("UTC")

                cost_frac = get_side_cost_bps(config, pt["market"], 1.0) / 10000.0
                future_bars = df[df["close_time"] > sig_close_ts]

                state = pt["state"]
                entry_time_utc = pt["entry_time_utc"]
                entry_price = pt["entry_price"]
                stop_level = float(pt["stop_level"])
                target_level = pt["target_level"]
                risk_per_share = float(pt["risk_per_share"])
                shares = pt["shares"]
                risk_usd = float(pt["risk_usd"])

                if state == "PENDING_OPEN":
                    if future_bars.empty:
                        # No next closed bar yet -> keep pending, mark latest close
                        last_c = float(df["close"].iloc[-1])
                        conn.execute(
                            "UPDATE paper_trades SET last_marked_price = ?, updated_at_utc = ? WHERE trade_id = ?",
                            (last_c, now_utc, pt["trade_id"]),
                        )
                        marked += 1
                        continue
                    bar0 = future_bars.iloc[0]
                    open_px = float(bar0["open"])
                    if open_px <= stop_level:
                        # Gapped below invalidation before entry -> cancel
                        conn.execute(
                            """
                            UPDATE paper_trades
                            SET state = 'CLOSED', exit_time_utc = ?, exit_price = ?, exit_reason = 'invalidated_at_open',
                                r_multiple = 0.0, pnl_usd = 0.0, updated_at_utc = ?
                            WHERE trade_id = ?
                            """,
                            (bar0["close_time"].isoformat(), open_px, now_utc, pt["trade_id"]),
                        )
                        closed += 1
                        continue
                    entry_price = open_px * (1.0 + cost_frac)
                    risk_per_share = max(entry_price - stop_level * (1.0 - cost_frac), 1e-6)
                    max_notional = float(config["portfolio"]["initial_capital_usd"]) * float(
                        config["portfolio"]["max_position_pct"]
                    )
                    shares = min(risk_usd / risk_per_share, max_notional / entry_price)
                    entry_time_utc = bar0["close_time"].isoformat()
                    state = "OPEN"
                    filled += 1

                # Evaluate OPEN position across subsequent bars
                entry_ts = pd.Timestamp(entry_time_utc)
                if entry_ts.tzinfo is None:
                    entry_ts = entry_ts.tz_localize("UTC")
                eval_bars = df[df["close_time"] >= entry_ts]
                exited = False
                for _, b in eval_bars.iterrows():
                    hit_stop = float(b["low"]) <= stop_level or float(b["open"]) <= stop_level
                    hit_target = target_level is not None and float(b["high"]) >= float(target_level)
                    if hit_stop or hit_target:
                        if float(b["open"]) <= stop_level:
                            ex_raw = float(b["open"])
                            reason = "stop_gap"
                        elif hit_stop and hit_target:
                            ex_raw = stop_level
                            reason = "stop_conservative_conflict"
                        elif hit_stop:
                            ex_raw = stop_level
                            reason = "stop"
                        else:
                            ex_raw = float(target_level)
                            reason = "target"
                        ex_exec = ex_raw * (1.0 - cost_frac)
                        pnl = float(shares) * (ex_exec - float(entry_price))
                        r_mult = pnl / max(float(shares) * risk_per_share, 1e-9)
                        conn.execute(
                            """
                            UPDATE paper_trades
                            SET state = 'CLOSED', entry_time_utc = ?, entry_price = ?, shares = ?,
                                risk_per_share = ?, exit_time_utc = ?, exit_price = ?, exit_reason = ?,
                                r_multiple = ?, pnl_usd = ?, last_marked_price = ?, last_marked_r = ?, updated_at_utc = ?
                            WHERE trade_id = ?
                            """,
                            (
                                entry_time_utc, entry_price, shares, risk_per_share,
                                b["close_time"].isoformat(), ex_exec, reason,
                                round(r_mult, 4), round(pnl, 2), ex_exec, round(r_mult, 4), now_utc,
                                pt["trade_id"],
                            ),
                        )
                        closed += 1
                        exited = True
                        break

                if not exited:
                    last_c = float(df["close"].iloc[-1])
                    mtm_r = (last_c * (1.0 - cost_frac) - float(entry_price)) / max(risk_per_share, 1e-9)
                    conn.execute(
                        """
                        UPDATE paper_trades
                        SET state = 'OPEN', entry_time_utc = ?, entry_price = ?, shares = ?,
                            risk_per_share = ?, last_marked_price = ?, last_marked_r = ?, updated_at_utc = ?
                        WHERE trade_id = ?
                        """,
                        (
                            entry_time_utc, entry_price, shares, risk_per_share,
                            last_c, round(mtm_r, 4), now_utc, pt["trade_id"],
                        ),
                    )
                    marked += 1

        return {"filled": filled, "closed": closed, "marked": marked}

    def evaluate_kill_switches(
        self, config: dict[str, Any], backtest_report: dict[str, Any]
    ) -> dict[str, dict[str, Any]]:
        """Evaluate pre-defined degradation criteria for every strategy and auto-halt failing strategies."""
        ks_cfg = config["kill_switch"]
        min_trades = int(ks_cfg["min_closed_paper_trades"])
        roll_win = int(ks_cfg["rolling_window_trades"])
        min_roll_exp = float(ks_cfg["min_rolling_expectancy_r"])
        max_consec = int(ks_cfg["max_consecutive_losses"])
        dd_mult = float(ks_cfg["max_paper_dd_multiple_of_oos"])
        dd_hard = float(ks_cfg["max_paper_dd_hard_cap"])
        risk_pct = float(config["portfolio"]["risk_per_trade_pct"])
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()

        results: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            for sid, sres in backtest_report.get("strategies", {}).items():
                closed_rows = conn.execute(
                    """
                    SELECT r_multiple, exit_time_utc
                    FROM paper_trades
                    WHERE strategy_id = ? AND state = 'CLOSED' AND COALESCE(exit_reason, '') != 'invalidated_at_open'
                    ORDER BY exit_time_utc ASC
                    """,
                    (sid,),
                ).fetchall()

                rs = [float(r["r_multiple"]) for r in closed_rows if r["r_multiple"] is not None]
                oos_dd = float(sres["combined_oos_metrics"]["max_drawdown"]) / 100.0
                dd_limit = min(max(oos_dd * dd_mult, 0.05), dd_hard)

                # Compute paper drawdown & consecutive losses
                eq = 1.0
                peak = 1.0
                paper_dd = 0.0
                consec_losses = 0
                max_consec_seen = 0
                for r in rs:
                    eq *= 1.0 + r * risk_pct
                    peak = max(peak, eq)
                    paper_dd = max(paper_dd, (peak - eq) / peak)
                    if r < 0:
                        consec_losses += 1
                        max_consec_seen = max(max_consec_seen, consec_losses)
                    else:
                        consec_losses = 0

                roll_exp = float(np.mean(rs[-roll_win:])) if len(rs) >= min_trades else None

                halted_reason = None
                if len(rs) >= min_trades and roll_exp is not None and roll_exp < min_roll_exp:
                    halted_reason = f"تدهور التوقع المتدحرج ({roll_exp:+.2f}R < {min_roll_exp:+.2f}R على آخر {min(len(rs), roll_win)} صفقات)"
                elif consec_losses >= max_consec:
                    halted_reason = f"سلسلة خسائر متتالية ({consec_losses} ≥ {max_consec})"
                elif paper_dd > dd_limit:
                    halted_reason = f"انخفاض تجريبي ({paper_dd*100:.1f}%) تجاوز سقف الإيقاف ({dd_limit*100:.1f}%)"

                status = "HALTED" if halted_reason else "ACTIVE"
                conn.execute(
                    """
                    INSERT INTO strategy_kill_switches (strategy_id, status, reason_ar, triggered_at_utc, updated_at_utc)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(strategy_id) DO UPDATE SET
                        status = excluded.status,
                        reason_ar = excluded.reason_ar,
                        triggered_at_utc = CASE WHEN excluded.status = 'HALTED' AND strategy_kill_switches.status != 'HALTED'
                                                THEN excluded.triggered_at_utc
                                                ELSE strategy_kill_switches.triggered_at_utc END,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (sid, status, halted_reason, now_utc if halted_reason else None, now_utc),
                )
                results[sid] = {
                    "strategy_id": sid,
                    "status": status,
                    "reason_ar": halted_reason,
                    "closed_paper_trades": len(rs),
                    "paper_expectancy_r": round(float(np.mean(rs)), 3) if rs else None,
                    "paper_win_rate": round(float(np.mean([1 if x > 0 else 0 for x in rs])) * 100.0, 1) if rs else None,
                    "paper_max_dd_pct": round(paper_dd * 100.0, 2),
                    "consecutive_losses": consec_losses,
                    "dd_halt_limit_pct": round(dd_limit * 100.0, 2),
                    "oos_benchmark": {
                        "expectancy_r": sres["combined_oos_metrics"]["expectancy_r"],
                        "win_rate": sres["combined_oos_metrics"]["win_rate"],
                        "max_drawdown": sres["combined_oos_metrics"]["max_drawdown"],
                    },
                }

        return results

    def get_dashboard_state(
        self, config: dict[str, Any], backtest_report: dict[str, Any]
    ) -> dict[str, Any]:
        ks = self.evaluate_kill_switches(config, backtest_report)
        with self._connect() as conn:
            signals = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM signals_log ORDER BY signal_id DESC LIMIT 100"
                ).fetchall()
            ]
            trades = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM paper_trades ORDER BY trade_id DESC LIMIT 100"
                ).fetchall()
            ]

        return {
            "kill_switch_rules": config["kill_switch"],
            "strategy_health": list(ks.values()),
            "signals_log": signals,
            "paper_trades": trades,
            "counts": {
                "signals_logged": len(signals),
                "open_or_pending": sum(1 for t in trades if t["state"] in ("PENDING_OPEN", "OPEN")),
                "closed": sum(1 for t in trades if t["state"] == "CLOSED"),
                "halted_strategies": sum(1 for v in ks.values() if v["status"] == "HALTED"),
            },
        }
