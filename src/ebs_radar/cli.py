"""Command-line interface for EBS-D Radar end-to-end research and operation."""

from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from ebs_radar.backtest.portfolio import simulate_combined_portfolio
from ebs_radar.backtest.validation import evaluate_all_strategies
from ebs_radar.config import REPORTS_DIR, load_config
from ebs_radar.data.store import load_all_datasets, refresh_all_data
from ebs_radar.paper.tracker import PaperTradingTracker
from ebs_radar.radar.scanner import scan_radar
from ebs_radar.reports.generator import generate_assumptions_log, generate_markdown_report


def cmd_fetch(cfg: dict, daily_only: bool = False) -> None:
    tf_filter = {"1d"} if daily_only else None
    label = "1D only" if daily_only else "1D/4H/1H/15m"
    print(f"[EBS-D Radar] Fetching & validating market data (Binance Spot + Yahoo Finance: {label})...")
    meta = refresh_all_data(cfg, max_workers=8, timeframes_filter=tf_filter)
    print(json.dumps(meta["summary"], indent=2, ensure_ascii=False))


def cmd_backtest(cfg: dict) -> None:
    print("[EBS-D Radar] Running multi-timeframe IS -> Walk-Forward (embargo) -> untouched Holdout backtests...")
    data = load_all_datasets(cfg)
    res = evaluate_all_strategies(cfg, data)
    oos_map = res.pop("_oos_trades_map")
    res["portfolio"] = simulate_combined_portfolio(
        cfg, res["strategies"], oos_map, data, include_needs_data_if_empty=True
    )
    (REPORTS_DIR / "backtest_report.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path = generate_markdown_report(cfg, res)
    assump_path = generate_assumptions_log(cfg)
    print(f"[EBS-D Radar] Reports generated:\n  - {md_path}\n  - {REPORTS_DIR / 'backtest_report.json'}\n  - {REPORTS_DIR / 'experiment_log.json'}\n  - {assump_path}")
    for sid, s in res["strategies"].items():
        c = s["combined_oos_metrics"]
        print(f"  {sid:26s} | {s['classification']:26s} | OOS n={c['trades_count']:3d} E[R]={c['expectancy_r']:+.3f} PF={c['profit_factor']:.2f}")


def cmd_scan(cfg: dict, live: bool = True) -> None:
    rep_path = REPORTS_DIR / "backtest_report.json"
    if not rep_path.exists():
        print("Backtest report missing. Run `backtest` first.", file=sys.stderr)
        sys.exit(1)
    report = json.loads(rep_path.read_text(encoding="utf-8"))
    tracker = PaperTradingTracker()
    tracker.update_paper_positions(cfg)
    ks = tracker.evaluate_kill_switches(cfg, report)
    halted = {sid for sid, st in ks.items() if st["status"] == "HALTED"}
    radar = scan_radar(cfg, report, halted_strategies=halted, open_paper_symbols=tracker.get_open_symbols(), fetch_live=live)
    logged = tracker.record_triggered_signals(radar, cfg)
    print(f"[EBS-D Radar] Scan complete | Active strategies: {len(radar['active_approved_strategies'])} | Counts: {radar['counts']} | Newly logged signals: {len(logged)}")
    for r in radar["rows"][:12]:
        print(f"  {r['symbol']:10s} | {r['market_timeframe']:18s} | {r['status']:18s} | {r['strategy']} | {r['short_reason']}")


def cmd_export_static(cfg: dict, out_dir: str = "public_site") -> None:
    """Export standalone Arabic RTL site + verified JSON snapshots for 100% free GitHub Pages hosting."""
    import shutil
    from pathlib import Path
    from ebs_radar.config import DOCS_DIR, PROJECT_ROOT
    from ebs_radar.data.store import load_metadata

    rep_path = REPORTS_DIR / "backtest_report.json"
    if not rep_path.exists():
        print("Backtest report missing. Run `backtest` first.", file=sys.stderr)
        sys.exit(1)

    report = json.loads(rep_path.read_text(encoding="utf-8"))
    tracker = PaperTradingTracker()
    tracker.update_paper_positions(cfg)
    ks = tracker.evaluate_kill_switches(cfg, report)
    halted = {sid for sid, st in ks.items() if st["status"] == "HALTED"}
    radar = scan_radar(cfg, report, halted_strategies=halted, open_paper_symbols=tracker.get_open_symbols(), fetch_live=True)
    tracker.record_triggered_signals(radar, cfg)
    paper_state = tracker.get_dashboard_state(cfg, report)

    assumptions_md = (DOCS_DIR / "ASSUMPTIONS_AND_LIMITATIONS.md").read_text(encoding="utf-8") if (DOCS_DIR / "ASSUMPTIONS_AND_LIMITATIONS.md").exists() else ""
    audit_payload = {
        "metadata": load_metadata(),
        "config_portfolio": cfg["portfolio"],
        "config_costs": cfg["costs"],
        "config_acceptance": cfg["acceptance"],
        "assumptions_markdown": assumptions_md,
    }

    dest = PROJECT_ROOT / out_dir
    data_dir = dest / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Copy web assets and rewrite /static/ paths to relative ./ for GitHub Pages subpath compatibility
    web_src = PROJECT_ROOT / "web"
    html = (web_src / "index.html").read_text(encoding="utf-8").replace('"/static/', '"./')
    (dest / "index.html").write_text(html, encoding="utf-8")
    shutil.copy2(web_src / "styles.css", dest / "styles.css")
    shutil.copy2(web_src / "app.js", dest / "app.js")

    (data_dir / "radar.json").write_text(json.dumps(radar, indent=2, ensure_ascii=False), encoding="utf-8")
    (data_dir / "backtests.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (data_dir / "paper.json").write_text(json.dumps(paper_state, indent=2, ensure_ascii=False), encoding="utf-8")
    (data_dir / "audit.json").write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EBS-D Radar] Static site exported cleanly to: {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="EBS-D Radar CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    p_fetch = sub.add_parser("fetch", help="Fetch and validate market data")
    p_fetch.add_argument("--daily-only", action="store_true", help="Fast refresh of 1D series only")
    sub.add_parser("backtest", help="Run full backtest, walk-forward, holdout, and portfolio report")
    p_scan = sub.add_parser("scan", help="Scan latest closed bars and sync paper trading ledger")
    p_scan.add_argument("--no-live", action="store_true", help="Skip live spot price lookup")
    p_exp = sub.add_parser("export-static", help="Export static Arabic RTL bundle for free GitHub Pages hosting")
    p_exp.add_argument("--out", default="public_site", help="Output directory")
    p_srv = sub.add_parser("serve", help="Start Arabic RTL web application server")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8080)
    sub.add_parser("all", help="Run fetch -> backtest -> scan sequentially")

    args = parser.parse_args()
    cfg = load_config()
    if args.command == "fetch":
        cmd_fetch(cfg, daily_only=args.daily_only)
    elif args.command == "backtest":
        cmd_backtest(cfg)
    elif args.command == "scan":
        cmd_scan(cfg, live=not args.no_live)
    elif args.command == "export-static":
        cmd_export_static(cfg, out_dir=args.out)
    elif args.command == "all":
        cmd_fetch(cfg)
        cmd_backtest(cfg)
        cmd_scan(cfg, live=True)
    elif args.command == "serve":
        uvicorn.run("ebs_radar.api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
