"""FastAPI web server for EBS-D Radar."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ebs_radar.backtest.portfolio import simulate_combined_portfolio
from ebs_radar.backtest.validation import evaluate_all_strategies
from ebs_radar.config import DOCS_DIR, PROJECT_ROOT, REPORTS_DIR, load_config
from ebs_radar.data.store import load_all_datasets, load_metadata, refresh_all_data
from ebs_radar.paper.tracker import PaperTradingTracker
from ebs_radar.radar.scanner import scan_radar
from ebs_radar.reports.generator import generate_assumptions_log, generate_markdown_report

WEB_DIR = PROJECT_ROOT / "web"

app = FastAPI(
    title="EBS-D Radar API",
    description="Evidence-Based Strategy Discovery & Trading Research Platform (Crypto Spot & US Equities — 1D/4H/1H/15m)",
    version="1.1.0",
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _load_report() -> dict[str, Any]:
    p = REPORTS_DIR / "backtest_report.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="لم يتم تشغيل الاختبارات التاريخية بعد. شغّل أمر backtest أولًا.",
        )
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/")
def serve_index() -> FileResponse:
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(str(idx))


@app.get("/api/health")
def health() -> dict[str, Any]:
    meta = load_metadata()
    rep_exists = (REPORTS_DIR / "backtest_report.json").exists()
    return {
        "status": "ok",
        "data_updated_at_utc": meta.get("updated_at_utc"),
        "backtest_report_ready": rep_exists,
    }


@app.get("/api/radar")
def get_radar(
    live: bool = Query(default=True, description="Fetch separate live spot prices alongside closed candles"),
    log_signals: bool = Query(default=True, description="Append newly triggered signals to immutable paper ledger"),
    timeframe: str = Query(default="all", description="Optional timeframe filter: all, 1d, 4h, 1h, 15m"),
) -> JSONResponse:
    cfg = load_config()
    report = _load_report()
    tracker = PaperTradingTracker()
    ks = tracker.evaluate_kill_switches(cfg, report)
    halted = {sid for sid, st in ks.items() if st["status"] == "HALTED"}
    open_syms = tracker.get_open_symbols()

    tf_filter = None if timeframe.lower() == "all" else timeframe.lower()
    radar = scan_radar(
        cfg,
        report,
        halted_strategies=halted,
        open_paper_symbols=open_syms,
        fetch_live=live,
        timeframe_filter=tf_filter,
    )
    if log_signals and tf_filter is None:
        newly_logged = tracker.record_triggered_signals(radar, cfg)
        radar["newly_logged_signals_count"] = len(newly_logged)
    return JSONResponse(content=radar)


@app.get("/api/backtests")
def get_backtests() -> JSONResponse:
    return JSONResponse(content=_load_report())


@app.get("/api/experiments")
def get_experiments() -> JSONResponse:
    p = REPORTS_DIR / "experiment_log.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Experiment log not found")
    return JSONResponse(content=json.loads(p.read_text(encoding="utf-8")))


@app.get("/api/paper")
def get_paper_state() -> JSONResponse:
    cfg = load_config()
    report = _load_report()
    tracker = PaperTradingTracker()
    tracker.update_paper_positions(cfg)
    state = tracker.get_dashboard_state(cfg, report)
    return JSONResponse(content=state)


@app.post("/api/paper/sync")
def sync_paper() -> JSONResponse:
    cfg = load_config()
    report = _load_report()
    tracker = PaperTradingTracker()
    upd = tracker.update_paper_positions(cfg)
    ks = tracker.evaluate_kill_switches(cfg, report)
    halted = {sid for sid, st in ks.items() if st["status"] == "HALTED"}
    radar = scan_radar(cfg, report, halted_strategies=halted, open_paper_symbols=tracker.get_open_symbols(), fetch_live=False)
    logged = tracker.record_triggered_signals(radar, cfg)
    return JSONResponse(
        content={
            "positions_update": upd,
            "newly_logged_signals": logged,
            "state": tracker.get_dashboard_state(cfg, report),
        }
    )


@app.get("/api/data-audit")
def get_data_audit() -> JSONResponse:
    meta = load_metadata()
    cfg = load_config()
    assumptions_md = ""
    a_path = DOCS_DIR / "ASSUMPTIONS_AND_LIMITATIONS.md"
    if a_path.exists():
        assumptions_md = a_path.read_text(encoding="utf-8")
    return JSONResponse(
        content={
            "metadata": meta,
            "config_portfolio": cfg["portfolio"],
            "config_costs": cfg["costs"],
            "config_acceptance": cfg["acceptance"],
            "assumptions_markdown": assumptions_md,
        }
    )


@app.post("/api/refresh-data")
def refresh_data_endpoint() -> JSONResponse:
    cfg = load_config()
    meta = refresh_all_data(cfg, max_workers=8)
    return JSONResponse(content={"updated_at_utc": meta["updated_at_utc"], "summary": meta["summary"]})


@app.post("/api/run-backtest")
def run_backtest_endpoint() -> JSONResponse:
    cfg = load_config()
    data = load_all_datasets(cfg)
    res = evaluate_all_strategies(cfg, data)
    oos_map = res.pop("_oos_trades_map")
    res["portfolio"] = simulate_combined_portfolio(
        cfg, res["strategies"], oos_map, data, include_needs_data_if_empty=True
    )
    (REPORTS_DIR / "backtest_report.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    generate_markdown_report(cfg, res)
    generate_assumptions_log(cfg)
    return JSONResponse(content={"status": "completed", "strategies": {k: v["classification"] for k, v in res["strategies"].items()}})
