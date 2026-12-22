"""Unit tests for immutable Paper Trading signal ledger and automatic strategy degradation kill-switch."""

from __future__ import annotations

import sqlite3

import pytest

from ebs_radar.config import load_config
from ebs_radar.paper.tracker import PaperTradingTracker


def test_signal_log_immutability_and_kill_switch(tmp_path):
    db_file = tmp_path / "test_paper.sqlite3"
    tracker = PaperTradingTracker(db_path=db_file)
    cfg = load_config()

    fake_radar = {
        "rows": [
            {
                "symbol": "BTCUSDT",
                "market": "crypto_spot",
                "timeframe": "1D",
                "primary_strategy_id": "CR_MOM_DONCHIAN_1D",
                "strategy": "اختراق زخم دونشيان (كريبتو)",
                "status": "تحقق الشرط",
                "closed_price": 90000.0,
                "closed_bar_time_utc": "2026-12-20T23:59:59+00:00",
                "invalidation_level": 84000.0,
                "target_rr": "3.0R",
                "short_reason": "إشارة اختبار.",
                "oos_summary": {"expectancy_r": 0.25},
            }
        ]
    }

    logged = tracker.record_triggered_signals(fake_radar, cfg)
    assert len(logged) == 1
    # Re-recording same bar must deduplicate
    logged_again = tracker.record_triggered_signals(fake_radar, cfg)
    assert len(logged_again) == 0

    # Verify DB trigger blocks retroactive UPDATE and DELETE on signals_log
    with sqlite3.connect(db_file) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE signals_log SET closed_price = 1.0")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM signals_log")

    # Simulate 6 consecutive full losses -> verify automatic kill-switch HALTS strategy
    with sqlite3.connect(db_file) as conn:
        for i in range(6):
            conn.execute(
                """
                INSERT INTO signals_log (
                    dedup_key, issued_at_utc, closed_bar_time_utc, symbol, market, timeframe,
                    strategy_id, strategy_name_ar, status_at_issue, closed_price,
                    invalidation_level, target_rr_text, short_reason, oos_expectancy_r
                ) VALUES (?, '2026-12-21T00:00:00Z', '2026-12-20T23:59:59Z', ?, 'crypto_spot', '1D',
                          'CR_MOM_DONCHIAN_1D', 'اختراق', 'تحقق الشرط', 100.0, 95.0, '3R', 'test', 0.2)
                """,
                (f"loss_{i}", f"SYM{i}"),
            )
            sid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                """
                INSERT INTO paper_trades (
                    signal_id, symbol, market, timeframe, strategy_id, state,
                    stop_level, risk_usd, exit_time_utc, r_multiple, pnl_usd, updated_at_utc
                ) VALUES (?, ?, 'crypto_spot', '1D', 'CR_MOM_DONCHIAN_1D', 'CLOSED',
                          95.0, 750.0, ?, -1.0, -750.0, '2026-12-21T00:00:00Z')
                """,
                (sid, f"SYM{i}", f"2026-12-21T0{i}:00:00Z"),
            )

    fake_report = {
        "strategies": {
            "CR_MOM_DONCHIAN_1D": {
                "combined_oos_metrics": {"expectancy_r": 0.25, "win_rate": 45.0, "max_drawdown": 12.0}
            }
        }
    }
    ks = tracker.evaluate_kill_switches(cfg, fake_report)
    assert ks["CR_MOM_DONCHIAN_1D"]["status"] == "HALTED"
    assert "CR_MOM_DONCHIAN_1D" in tracker.get_halted_strategies()
