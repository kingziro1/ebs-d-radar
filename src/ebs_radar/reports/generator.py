"""Reproducible Arabic backtest report & assumptions/limitations document generator."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from ebs_radar.config import DOCS_DIR, REPORTS_DIR, ensure_dirs
from ebs_radar.data.store import load_metadata


def generate_markdown_report(config: dict[str, Any], report: dict[str, Any]) -> Path:
    """Render a complete, reproducible Arabic Markdown backtest report from verified JSON outputs."""
    ensure_dirs()
    meta = load_metadata()
    now_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    splits = report["splits"]
    mt = report["multiple_testing_summary"]
    port = report.get("portfolio", {})

    lines: list[str] = [
        "# تقرير الاختبارات التاريخية القابل لإعادة الإنتاج — EBS-D Radar",
        "",
        f"- **تاريخ التوليد**: `{now_str}`",
        f"- **آخر تحديث للبيانات**: `{meta.get('updated_at_utc', 'N/A')}`",
        f"- **فترة التطوير (IS)**: `{splits['dev']}`",
        f"- **التحقق المتدحرج (Walk-Forward OOS)**: `{splits['wf_oos']}`",
        f"- **الاختبار النهائي المستقل (Final Holdout OOS)**: `{splits['holdout_oos']}`",
        f"- **عداد التجارب التراكمي الدائم**: `{mt.get('cumulative_trials_all_time', mt['total_parameter_trials'])}` تجربة تراكمية (`{mt['total_parameter_trials']}` في الدورة الحالية) | عتبة Bonferroni: `p < {mt.get('bonferroni_alpha', 0.0005)}` | معيار اليقين الإحصائي: `DSR ≥ {mt.get('dsr_certified_threshold', 0.95)}` و`BH-FDR q < 0.05`.",
        "",
        "> **تنبيه منهجي**: جميع النتائج أدناه مبنية على بيانات تاريخية حقيقية بعد احتساب التكاليف الواقعية والانزلاق والسبريد والافتراض المحافظ لتعارض الوقف والهدف داخل نفس الشمعة (افتراض ضرب الوقف أولًا). أي استراتيجية تجتاز OOS لكن `DSR < 0.95` تُصنَّف **متابعة تجريبية فقط (Paper Only)**. الأداء التاريخي لا يضمن أرباحًا مستقبلية.",
        "",
        "---",
        "",
        "## 1. ملخص التصنيف النهائي ومستوى اليقين الإحصائي (خارج العينة)",
        "",
        "| الاستراتيجية | السوق / الفريم | مستوى اليقين الإحصائي | صفقات OOS (Holdout) | نجاح % | ربح/خسارة | التوقع (R) | PF | أقصى انخفاض | العائد OOS | Sharpe / Luck Bar | DSR (الحد 0.95) | BH-FDR q |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sid, s in report["strategies"].items():
        c = s["combined_oos_metrics"]
        h = s["holdout_oos_metrics"]
        mkt_lbl = "كريبتو Spot" if s["market"] == "crypto_spot" else "أسهم أمريكية"
        tier = s.get("statistical_tier", s["classification"])
        ddiag = s.get("dsr_diagnostics", {})
        sr_vs_luck = f"{ddiag.get('sr_annualized', 0):.2f} / {ddiag.get('luck_bar_annualized', 0):.2f}"
        lines.append(
            f"| `{sid}` ({s['name_ar']}) | {mkt_lbl} / {s['timeframe']} | **{tier}** "
            f"| {c['trades_count']} ({h['trades_count']}) | {c['win_rate']}% | {c['payoff_ratio']:.2f} "
            f"| {c['expectancy_r']:+.3f}R | {c['profit_factor']:.2f} | {c['max_drawdown']:.1f}% "
            f"| {c['total_return']:+.1f}% | {sr_vs_luck} "
            f"| {s['deflated_sharpe_prob']:.2f} | {s['bh_fdr_q_value']:.3f} |"
        )

    lines += [
        "",
        "## 2. الفصل بين نتائج التطوير (IS) وWalk-Forward والاختبار النهائي (Holdout)",
        "",
    ]
    for sid, s in report["strategies"].items():
        d = s["dev_metrics"]
        w = s["wf_oos_metrics"]
        h = s["holdout_oos_metrics"]
        cs = s["cost_stress"]
        sw = s.get("split_window", {})
        ddiag = s.get("dsr_diagnostics", {})
        sw_line = (
            f"- **نطاق الاختبار والتكاليف**: IS `{sw.get('dev')}` | WF `{sw.get('wf_oos')}` | Holdout `{sw.get('holdout_oos')}` | أيام OOS `{sw.get('oos_calendar_days')}` | تكلفة `{sw.get('side_cost_bps', 0)*2:.0f} bps` ذهابًا وإيابًا."
            if sw
            else ""
        )
        dsr_line = (
            f"- **اختبار تعدد المحاولات (Luck Bar & DSR)**: `Sharpe = {ddiag.get('sr_annualized', 0):.2f}` مقابل عتبة الحظ `Luck Bar = {ddiag.get('luck_bar_annualized', 0):.2f}` (بناءً على `{ddiag.get('n_trials_used', 0)}` محاولة تراكمية) ← **`DSR = {s['deflated_sharpe_prob']:.2f}`** | `BH-FDR q = {s['bh_fdr_q_value']:.3f}` | مستوى اليقين: **{s.get('statistical_tier', s['classification'])}**."
        )
        lines += [
            f"### `{sid}` — {s['name_ar']} ({s['timeframe']}) (`{s.get('statistical_tier', s['classification'])}`)",
            sw_line,
            dsr_line,
            f"- **المعلمات المقفلة قبل Holdout**: `{s['locked_params']}` (نسبة المعلمات المجاورة الموجبة في التطوير: `{s['neighbor_positive_ratio']}%`).",
            f"- **سبب التصنيف**: {' ؛ '.join(s['classification_reasons'])}",
            "",
            "| الفترة | الصفقات | نسبة النجاح | ربح/خسارة | التوقع (R) | Profit Factor | أقصى انخفاض | العائد | التعرض |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| التطوير (IS) | {d['trades_count']} | {d['win_rate']}% | {d['payoff_ratio']:.2f} | {d['expectancy_r']:+.3f}R | {d['profit_factor']:.2f} | {d['max_drawdown']:.1f}% | {d['total_return']:+.1f}% | {d['exposure_pct']:.1f}% |",
            f"| Walk-Forward (OOS) | {w['trades_count']} | {w['win_rate']}% | {w['payoff_ratio']:.2f} | {w['expectancy_r']:+.3f}R | {w['profit_factor']:.2f} | {w['max_drawdown']:.1f}% | {w['total_return']:+.1f}% | {w['exposure_pct']:.1f}% |",
            f"| الاختبار النهائي (Holdout) | {h['trades_count']} | {h['win_rate']}% | {h['payoff_ratio']:.2f} | {h['expectancy_r']:+.3f}R | {h['profit_factor']:.2f} | {h['max_drawdown']:.1f}% | {h['total_return']:+.1f}% | {h['exposure_pct']:.1f}% |",
            "",
            f"- **حساسية التكاليف (OOS)**: أساسي `1.0x` ({cs['1.0x']['round_trip_bps']} bps RT) = `{cs['1.0x']['expectancy_r']:+.3f}R` | `1.5x` = `{cs['1.5x']['expectancy_r']:+.3f}R` | `2.0x` = `{cs['2.0x']['expectancy_r']:+.3f}R`.",
        ]
        regs = s["combined_oos_metrics"].get("regimes", {})
        if regs:
            reg_str = " | ".join(
                f"{rk}: {rv['trades']} صفقة، توقع {rv['expectancy_r']:+.3f}R، نجاح {rv['win_rate']}%"
                for rk, rv in regs.items()
            )
            lines.append(f"- **الأداء حسب حالات السوق (OOS)**: {reg_str}")
        if s.get("etf_subset_oos"):
            e = s["etf_subset_oos"]
            lines.append(
                f"- **فحص تحيز البقاء (صناديق ETFs فقط OOS)**: `{e['trades_count']}` صفقة، التوقع `{e['expectancy_r']:+.3f}R`، `PF={e['profit_factor']:.2f}`."
            )
        lines.append("")

    # Baselines comparison
    lines += [
        "---",
        "",
        "## 3. المقارنة مع خطوط الأساس (Baselines)",
        "",
        "| السوق | خط الأساس | عائد WF (2023–2024) | أقصى انخفاض WF | عائد Holdout (2025–2026) | أقصى انخفاض Holdout |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mkt, bdata in report["baselines"].items():
        mkt_lbl = "كريبتو Spot" if mkt == "crypto_spot" else "أسهم أمريكية"
        bench = bdata["benchmark_symbol"]
        bh_wf = bdata["wf_oos"]["buy_and_hold"]
        bh_ho = bdata["holdout_oos"]["buy_and_hold"]
        lines.append(
            f"| {mkt_lbl} | Buy & Hold `{bench}` | {bh_wf['total_return']:+.1f}% | {bh_wf['max_drawdown']:.1f}% | {bh_ho['total_return']:+.1f}% | {bh_ho['max_drawdown']:.1f}% |"
        )
        ma_key = [k for k in bdata["wf_oos"] if k != "buy_and_hold"][0]
        ma_wf = bdata["wf_oos"][ma_key]
        ma_ho = bdata["holdout_oos"][ma_key]
        lines.append(
            f"| {mkt_lbl} | فلتر متوسط بسيط `{bench}` ({ma_key}) | {ma_wf['total_return']:+.1f}% | {ma_wf['max_drawdown']:.1f}% | {ma_ho['total_return']:+.1f}% | {ma_ho['max_drawdown']:.1f}% |"
        )

    # Combined Portfolio
    lines += [
        "",
        "---",
        "",
        "## 4. اختبار المحفظة المجمعة (تزامن الإشارات + قيود رأس المال والارتباط)",
        "",
        f"- **الاستراتيجيات المدرجة**: `{', '.join(port.get('included_strategies', [])) or 'لا يوجد'}` ({port.get('selection_note', '')})",
    ]
    if port.get("combined_oos"):
        pw = port["wf_oos"]
        ph = port["holdout_oos"]
        pc = port["combined_oos"]
        rej = port.get("rejected_by_constraints", {})
        lines += [
            f"- **الإشارات المرشحة / المنفذة**: `{port['candidate_signals_total']}` مرشحة ← `{port['executed_trades_total']}` منفذة (المرفوضة بالقيود: `{rej}`).",
            "",
            "| فترة المحفظة | الصفقات | نسبة النجاح | التوقع (R) | Profit Factor | أقصى انخفاض | العائد | التعرض |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| Walk-Forward OOS (2023–2024) | {pw['trades_count']} | {pw['win_rate']}% | {pw['expectancy_r']:+.3f}R | {pw['profit_factor']:.2f} | {pw['max_drawdown']:.1f}% | {pw['total_return']:+.1f}% | {pw['exposure_pct']:.1f}% |",
            f"| Final Holdout (2025–2026) | {ph['trades_count']} | {ph['win_rate']}% | {ph['expectancy_r']:+.3f}R | {ph['profit_factor']:.2f} | {ph['max_drawdown']:.1f}% | {ph['total_return']:+.1f}% | {ph['exposure_pct']:.1f}% |",
            f"| إجمالي خارج العينة (2023–2026) | {pc['trades_count']} | {pc['win_rate']}% | {pc['expectancy_r']:+.3f}R | {pc['profit_factor']:.2f} | {pc['max_drawdown']:.1f}% | {pc['total_return']:+.1f}% | {pc['exposure_pct']:.1f}% |",
        ]

    out_path = REPORTS_DIR / "backtest_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def generate_assumptions_log(config: dict[str, Any]) -> Path:
    """Write a clear, explicit log of temporary assumptions, data limitations, and operational constraints."""
    ensure_dirs()
    p = config["portfolio"]
    c = config["costs"]
    content = f"""# سجل الافتراضات المؤقتة والقيود المنهجية — EBS-D Radar

> **إخلاء مسؤولية مهم**: جميع القيم الافتراضية أدناه هي **افتراضات بحثية مؤقتة** قابلة للتعديل في [`config.yaml`](../config.yaml)، ولا تُعد بأي حال موافقة على مخاطرة مالية أو توصية استثمارية.

## 1. الافتراضات المؤقتة لإدارة رأس المال والمخاطرة (قابلة للتعديل)
- **رأس المال التجريبي البحثي**: `${p['initial_capital_usd']:,.0f}`
- **المخاطرة لكل صفقة (1R)**: `{p['risk_per_trade_pct']*100:.2f}%` من رأس المال.
- **الحد الأقصى لحجم المركز الواحد**: `{p['max_position_pct']*100:.0f}%` من المحفظة.
- **الحد الأقصى للمراكز المفتوحة المتزامنة**: `{p['max_open_positions']}` مراكز.
- **سقف المخاطرة المفتوحة الكلي (Portfolio Heat)**: `{p['max_portfolio_heat_pct']*100:.2f}%`.
- **سقف التعرض لسوق واحد**: `{p['max_market_exposure_pct']*100:.0f}%`.
- **ضبط الارتباط**: حد أقصى `{p['max_correlated_positions']}` مراكز ذات ارتباط متدحرج (60 يومًا) ≥ `{p['correlation_warning_threshold']}`.
- **قيود المرحلة الأولى**: شراء فوري فقط (Long-only Spot / Cash Equity)، بدون رافعة مالية (`1.0x`) وبدون بيع على المكشوف.

## 2. افتراضات التنفيذ والتكاليف (متعددة الأطر الزمنية: 1D / 4H / 1H / 15m)
- **توقيت التنفيذ**: تُحسب جميع الإشارات حصريًا على **آخر شمعة مغلقة** (bar `t`)، ويفترض التنفيذ الواقعي عند **افتتاح الشمعة التالية** (`t+1 open`).
- **العملات الرقمية Spot**:
  - `1D` و`4H`: `{c['crypto_spot']['fee_bps']}` bps رسوم + `{c['crypto_spot']['half_spread_bps']}` bps نصف سبريد + `{c['crypto_spot']['slippage_bps']}` bps انزلاق = `25 bps` لكل جهة (`50 bps` ذهابًا وإيابًا).
  - `1H` و`15m` (أعلى العملات سيولة فقط): `{c['crypto_spot']['intraday_fee_bps']}` bps + `{c['crypto_spot']['intraday_half_spread_bps']}` bps + `{c['crypto_spot']['intraday_slippage_bps']}` bps = `20 bps` لكل جهة (`40 bps` ذهابًا وإيابًا).
- **الأسهم الأمريكية**:
  - `1D`: `{c['us_equities']['fee_bps']}` bp رسوم + `{c['us_equities']['half_spread_bps']}` bps نصف سبريد + `{c['us_equities']['slippage_bps']}` bps انزلاق = `11 bps` لكل جهة (`22 bps` ذهابًا وإيابًا).
  - `4H` و`1H` و`15m` (أكثر 16 صندوقًا وسهمًا سيولة): `7 bps` لكل جهة (`14 bps` ذهابًا وإيابًا).
- **بناء فريم 4H للأسهم الأمريكية**: يُبنى سببيًا من شموع الساعة للجلسة النظامية (`09:30–13:30 ET` كتلة أولى، `13:30–16:00 ET` كتلة ثانية) دون خلط بين أيام تداول مختلفة أو تسريب للمستقبل.
- **تعارض الوقف والهدف داخل الشمعة نفسها**: تم اعتماد **افتراض محافظ معلن**؛ إذا شمل مدى الشمعة `[low, high]` كلاً من الوقف والهدف، يُفترض تحقق **وقف الخسارة أولًا**.
- **فجوات الافتتاح عبر الوقف**: إذا افتتحت الشمعة أسفل مستوى الوقف، يُحتسب الخروج بسعر الافتتاح الفعلي مع التكاليف لا بسعر الوقف النظري.
- **انقسامات الأسهم والتوزيعات**: تستخدم البيانات اليومية أسعار OHLC معدلة للانقسامات (Split-Adjusted) لتطابق التنفيذ والوقف، مع إضافة التوزيعات النقدية (Cash Dividends) فعليًا في يوم الاستحقاق (`ex-date`) لكل مركز مفتوح.

## 3. قيود البيانات وتحيز البقاء وتغطية الفريمات اللحظية
- **قيد تغطية فريم `15m` للأسهم الأمريكية (Yahoo Finance)**: يقتصر مصدر Yahoo Finance المجاني على آخر **60 يوم تداول فقط (~3 أشهر)** لبيانات `15m`، وهو نطاق غير كافٍ لاختبار أنظمة سوق متعددة (صعود/هبوط/تذبذب). لذلك فرضنا **بوابة تغطية مسبقة** (`≥ 180 يومًا تقويميًا في OOS`) تمنع اعتماد أي استراتيجية `15m` للأسهم قبل ربط مزود لحظي طويل المدى (مثل Polygon.io أو Databento أو Alpaca SIP).
- **الأسهم الأمريكية الفردية (Tier B)**: مصدر Yahoo Finance العام لا يوفر سجل الشركات المشطوبة أو المكونات التاريخية لمؤشر S&P 500 لحظة بلحظة (Point-in-Time Constituents). لتقليص هذا التحيز وقياس أثره:
  1. تم دمج 14 صندوق مؤشر وقطاع سائل (ETFs) ذات تحيز بقاء شبه معدوم.
  2. تم تضمين أسهم متعثرة/متراجعة تاريخيًا (`INTC`, `BA`, `PFE`, `DIS`, `NKE`) إلى جانب الأسهم القيادية.
  3. يعرض التقرير حساسية **صناديق ETFs فقط** مقارنة بكامل قائمة الأسهم.
  4. **قيد متبقٍ**: للانتقال لاحقًا إلى بحث مؤسسي خالٍ تمامًا من تحيز البقاء على الأسهم الفردية، يلزم الاشتراك في مزود Point-in-Time يشمل الأسهم المشطوبة (مثل Norgate Data أو CRSP).
- **العملات الرقمية Spot**: قائمة Binance العامة لا تعيد بيانات العملات المشطوبة بالكامل (مثل `LUNA`/`FTT`). تم تضمين عملات سابقة عالية القيمة شهدت هبوطًا 80–95% (`ALGO`, `FIL`, `DOT`, `ATOM`, `LTC`, `BCH`, `ETC`) مع فلتر سيولة ديناميكي تاريخي (`≥ $10M` وسيط 20 يومًا).
- **أحداث الأرباح والأخبار**: لا تشمل المصادر المجانية جدول مواعيد إعلانات الأرباح التاريخية (Earnings Calendar)، لذا تعتمد الحماية على الوقف الصارم والحد الأقصى لحجم المركز وتنبيه التقلب الاستثنائي.

## 4. الأمان والربط الخارجي
- يعمل النظام بالكامل ببيانات السوق العامة دون الحاجة لأي مفاتيح API.
- في حال ربط حساب تداول مستقبلاً للمقارنة، تُحفظ المفاتيح في `.env` خارج Git وتُقصر الصلاحيات على **القراءة فقط (Read-Only)**.
"""
    out = DOCS_DIR / "ASSUMPTIONS_AND_LIMITATIONS.md"
    out.write_text(content, encoding="utf-8")
    return out
