/* EBS-D Radar — Frontend Application Logic */

const state = {
  radar: null,
  backtests: null,
  paper: null,
  audit: null,
};

function fmtUtc(iso) {
  if (!iso) return "—";
  try {
    const d = new Date(iso);
    return d.toISOString().replace("T", " ").slice(0, 16) + " UTC";
  } catch {
    return iso;
  }
}

function fmtUsd(v) {
  if (v == null || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `$${(n / 1e3).toFixed(0)}K`;
  return `$${n.toFixed(0)}`;
}

function fmtPrice(px) {
  if (px == null) return "—";
  const n = Number(px);
  if (n >= 1000) return n.toLocaleString("en-US", { maximumFractionDigits: 1 });
  if (n >= 10) return n.toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (n >= 1) return n.toFixed(3);
  return n.toFixed(4);
}

function statusBadge(status) {
  if (status === "تحقق الشرط") return `<span class="badge badge-triggered">${status}</span>`;
  if (status === "اقترب من التفعيل") return `<span class="badge badge-near">${status}</span>`;
  if (status === "مراقبة") return `<span class="badge badge-watch">${status}</span>`;
  return `<span class="badge badge-invalidated">${status}</span>`;
}

function classBadge(cls) {
  if (cls && cls.includes("معتمدة إحصائيًا")) return `<span class="badge badge-accepted">${cls}</span>`;
  if (cls && (cls.includes("متابعة تجريبية") || cls === "مقبولة للمتابعة التجريبية")) return `<span class="badge badge-watch">${cls}</span>`;
  if (cls === "تحتاج بيانات إضافية") return `<span class="badge badge-needs">${cls}</span>`;
  return `<span class="badge badge-rejected">${cls}</span>`;
}

function toneSigned(val, suffix = "") {
  const n = Number(val);
  const cls = n > 0 ? "tone-green" : n < 0 ? "tone-red" : "tone-muted";
  const sign = n > 0 ? "+" : "";
  return `<span class="mono ${cls}">${sign}${n}${suffix}</span>`;
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt}`);
  }
  return res.json();
}

let isStaticSite = false;

function withCacheBust(url) {
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}t=${Date.now()}`;
}

async function fetchEndpoint(apiUrl, staticPath) {
  if (isStaticSite) {
    return fetchJson(withCacheBust(staticPath), { cache: "no-store" });
  }
  try {
    return await fetchJson(apiUrl, { cache: "no-store" });
  } catch (err) {
    // Fallback cleanly to static pre-built snapshots (e.g. GitHub Pages free hosting)
    const data = await fetchJson(withCacheBust(staticPath), { cache: "no-store" });
    isStaticSite = true;
    return data;
  }
}

async function refreshLiveCryptoInBrowser(radarData) {
  if (!radarData || !Array.isArray(radarData.rows)) return 0;
  try {
    const res = await fetch("https://data-api.binance.vision/api/v3/ticker/price", { cache: "no-store" });
    if (!res.ok) return 0;
    const tickers = await res.json();
    const priceMap = new Map();
    for (const item of tickers) {
      if (item && item.symbol && item.price != null) {
        priceMap.set(item.symbol, Number(item.price));
      }
    }
    const nowIso = new Date().toISOString();
    let updated = 0;
    for (const r of radarData.rows) {
      if (r.market === "crypto_spot" && priceMap.has(r.symbol)) {
        const px = priceMap.get(r.symbol);
        r.live_price = Number(px.toFixed(4));
        r.live_price_time_utc = nowIso;
        if (r.closed_price > 0) {
          r.live_diff_pct = Number((((px - r.closed_price) / r.closed_price) * 100).toFixed(2));
        }
        updated += 1;
      }
    }
    const box = document.getElementById("liveCheckedBox");
    const el = document.getElementById("liveCheckedAt");
    if (box && el) {
      el.textContent = fmtUtc(nowIso);
      box.classList.remove("hidden");
    }
    return updated;
  } catch {
    return 0;
  }
}

function showRefreshFeedback(msg) {
  const el = document.getElementById("refreshFeedback");
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
}

/* ==================== RADAR TAB ==================== */
function renderRadar() {
  const data = state.radar;
  if (!data) return;

  document.getElementById("dataUpdatedAt").textContent = fmtUtc(data.data_updated_at_utc);
  document.getElementById("kpiTriggered").textContent = data.counts.triggered;
  document.getElementById("kpiNear").textContent = data.counts.near;
  document.getElementById("kpiWatch").textContent = data.counts.watch;
  document.getElementById("kpiInvalidated").textContent = data.counts.invalidated;
  document.getElementById("rankingNote").textContent = data.ranking_methodology_ar || "";

  // Transparent per-timeframe acceptance status strip (1D / 4H / 1H / 15m)
  const tfBar = document.getElementById("timeframeStatusBar");
  if (tfBar && data.timeframe_summary) {
    tfBar.innerHTML = ["1D", "4H", "1H", "15M"]
      .map((tf) => {
        const s = data.timeframe_summary[tf] || { accepted: 0, needs_data: 0, rejected: 0 };
        const label = tf === "15M" ? "15m" : tf;
        const tone = s.accepted > 0 ? "tone-green" : s.needs_data > 0 ? "tone-amber" : "tone-muted";
        return `<span class="meta-pill"><strong class="mono">${label}</strong>: <span class="${tone}">${s.accepted} مقبولة</span> / ${s.needs_data} تحتاج بيانات / ${s.rejected} مرفوضة</span>`;
      })
      .join("");
  }

  // Global warnings shown ONLY when present
  const warnBox = document.getElementById("globalWarnings");
  if (data.warnings && data.warnings.length > 0) {
    warnBox.innerHTML = data.warnings.map((w) => `<div>⚠ ${w}</div>`).join("");
    warnBox.classList.remove("hidden");
  } else {
    warnBox.innerHTML = "";
    warnBox.classList.add("hidden");
  }

  const mFilter = document.getElementById("filterMarket").value;
  const tfFilter = (document.getElementById("filterTimeframe")?.value || "all").toUpperCase();
  const sFilter = document.getElementById("filterStatus").value;
  const q = document.getElementById("filterSearch").value.trim().toUpperCase();

  let rows = data.rows || [];
  rows = rows.filter((r) => {
    if (mFilter !== "all" && r.market !== mFilter) return false;
    if (tfFilter !== "ALL") {
      const hasTf =
        String(r.timeframe || "").toUpperCase() === tfFilter ||
        (r.all_strategies_detail || []).some((sd) => String(sd.timeframe || "").toUpperCase() === tfFilter);
      if (!hasTf) return false;
    }
    if (sFilter === "active_focus" && r.status === "أُبطلت الفكرة") return false;
    else if (sFilter !== "all" && sFilter !== "active_focus" && r.status !== sFilter) return false;
    if (q && !r.symbol.toUpperCase().includes(q)) return false;
    return true;
  });

  const tbody = document.getElementById("radarBody");
  if (rows.length === 0) {
    const tfAccepted =
      tfFilter === "ALL"
        ? (data.active_approved_strategies || []).length
        : (data.timeframe_summary?.[tfFilter]?.accepted || 0);
    const tfDisplay = tfFilter === "15M" ? "15m" : tfFilter;
    const msg =
      tfAccepted === 0
        ? `لا توجد استراتيجية مقبولة نشطة على الفريم المحدد (${tfDisplay})؛ يمتنع النظام عن إصدار إشارات عند غياب ميزة مثبتة خارج العينة — راجع تبويب (تقرير الاختبارات).`
        : "لا توجد أصول مطابقة لمرشحات العرض الحالية.";
    tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">${msg}</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map((r) => {
      const liveHtml =
        r.live_price != null
          ? `<span class="live-tag mono" title="السعر اللحظي (منفصل عن شمعة الإشارة المغلقة)">لحظي ${fmtPrice(r.live_price)}</span>`
          : "";
      const warnTag =
        r.warnings && r.warnings.length > 0
          ? `<span class="warn-dot" title="${r.warnings.join(" | ")}">تنبيه</span>`
          : "";
      return `
        <tr data-symbol="${r.symbol}" data-market="${r.market}">
          <td>
            <div class="asset-cell">
              <div><span class="asset-sym">${r.symbol}</span>${warnTag}</div>
              <div class="asset-prices">
                <span class="mono">إغلاق ${fmtPrice(r.closed_price)}</span>
                ${liveHtml}
              </div>
            </div>
          </td>
          <td>${r.market_timeframe}</td>
          <td>${r.strategy}</td>
          <td>${statusBadge(r.status)}</td>
          <td class="mono">${r.trigger_zone}</td>
          <td class="mono">${r.invalidation}</td>
          <td class="mono">${r.target_rr}</td>
          <td class="reason-cell">${r.short_reason}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-symbol]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const sym = tr.getAttribute("data-symbol");
      const mkt = tr.getAttribute("data-market");
      const found = (data.rows || []).find((x) => x.symbol === sym && x.market === mkt);
      if (found) openDrawer(found);
    });
  });
}

function openDrawer(row) {
  document.getElementById("drawerTitle").textContent = `${row.symbol} — ${row.market_timeframe}`;
  document.getElementById("drawerSub").textContent = `${row.strategy} | ${row.status}`;

  const agreeNote = row.agreement_note ? `<div class="note-box">${row.agreement_note}</div>` : "";
  const warnBlock =
    row.warnings && row.warnings.length > 0
      ? `<div class="note-box"><strong>تنبيهات الأصل:</strong> ${row.warnings.join(" — ")}</div>`
      : "";

  const stratListHtml = (row.all_strategies_detail || [])
    .map(
      (s) => `
      <div style="padding:8px 0; border-bottom:1px solid var(--border);">
        <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:4px;">
          <strong>${s.name_ar}</strong>
          ${statusBadge(s.status)}
        </div>
        <div style="font-size:12.5px; color:var(--ink-secondary);">${s.short_reason}</div>
        <div class="mono" style="font-size:11.5px; color:var(--ink-muted); margin-top:4px;">
          التفعيل: ${s.trigger_zone} | الإبطال: ${s.invalidation} | الهدف: ${s.target_rr}
        </div>
      </div>`
    )
    .join("");

  document.getElementById("drawerContent").innerHTML = `
    ${warnBlock}
    ${agreeNote}
    <div class="drawer-section">
      <h4>بيانات الشمعة المغلقة مقابل السعر اللحظي</h4>
      <div class="kv-grid">
        <div class="kv-item"><span class="k">سعر آخر شمعة مغلقة (معتمد للإشارة)</span><span class="v mono">${fmtPrice(row.closed_price)}</span></div>
        <div class="kv-item"><span class="k">توقيت إغلاق الشمعة</span><span class="v mono">${fmtUtc(row.closed_bar_time_utc)}</span></div>
        <div class="kv-item"><span class="k">السعر اللحظي (استرشادي فقط)</span><span class="v mono">${row.live_price != null ? fmtPrice(row.live_price) : "غير متوفر"}</span></div>
        <div class="kv-item"><span class="k">الفارق عن الإغلاق</span><span class="v">${row.live_diff_pct != null ? toneSigned(row.live_diff_pct, "%") : "—"}</span></div>
      </div>
    </div>

    <div class="drawer-section">
      <h4>الأداء التاريخي خارج العينة ومستوى اليقين الإحصائي (بعد التكاليف)</h4>
      <div style="margin-bottom:8px;">${classBadge(row.oos_summary.statistical_tier || "متابعة تجريبية")}</div>
      <div class="kv-grid">
        <div class="kv-item"><span class="k">التوقع لكل صفقة (R)</span><span class="v">${toneSigned(row.oos_summary.expectancy_r, "R")}</span></div>
        <div class="kv-item"><span class="k">Profit Factor</span><span class="v mono">${row.oos_summary.profit_factor}</span></div>
        <div class="kv-item"><span class="k">عدد صفقات العينة OOS</span><span class="v mono">${row.oos_summary.trades_count}</span></div>
        <div class="kv-item"><span class="k">أقصى انخفاض تاريخي OOS</span><span class="v mono">${row.oos_summary.max_drawdown}%</span></div>
        <div class="kv-item"><span class="k">Deflated Sharpe (الحد 0.95)</span><span class="v mono">${row.oos_summary.dsr_prob != null ? Number(row.oos_summary.dsr_prob).toFixed(2) : "—"}</span></div>
        <div class="kv-item"><span class="k">Sharpe / عتبة الحظ (Luck Bar)</span><span class="v mono">${row.oos_summary.sr_annualized != null ? `${row.oos_summary.sr_annualized} / ${row.oos_summary.luck_bar_annualized}` : "—"}</span></div>
      </div>
    </div>

    <div class="drawer-section">
      <h4>معيار الترتيب الشفاف والسيولة والمخاطرة (ليس نسبة ثقة)</h4>
      <div class="kv-grid">
        <div class="kv-item"><span class="k">درجة الترتيب المركّبة</span><span class="v mono">${row.rank_score} / 100</span></div>
        <div class="kv-item"><span class="k">وسيط السيولة 20 يومًا</span><span class="v mono">${fmtUsd(row.median_dollar_vol_20d)}</span></div>
        <div class="kv-item"><span class="k">مكوّن OOS (45%)</span><span class="v mono">${row.rank_breakdown.oos_performance_weight_45}</span></div>
        <div class="kv-item"><span class="k">مكوّن السيولة (25%)</span><span class="v mono">${row.rank_breakdown.liquidity_weight_25}</span></div>
        <div class="kv-item"><span class="k">مكوّن المخاطرة والارتباط (30%)</span><span class="v mono">${row.rank_breakdown.risk_and_exposure_weight_30}</span></div>
        <div class="kv-item"><span class="k">ATR(14) كنسبة من السعر</span><span class="v mono">${row.atr_pct}%</span></div>
      </div>
    </div>

    <div class="drawer-section">
      <h4>تفاصيل الاستراتيجيات على هذا الأصل</h4>
      ${stratListHtml}
    </div>
  `;

  document.getElementById("drawerBackdrop").classList.remove("hidden");
  document.getElementById("detailDrawer").classList.remove("hidden");
}

function closeDrawer() {
  document.getElementById("drawerBackdrop").classList.add("hidden");
  document.getElementById("detailDrawer").classList.add("hidden");
}

/* ==================== BACKTESTS TAB ==================== */
function renderBacktests() {
  const bt = state.backtests;
  if (!bt) return;

  document.getElementById("btSplitsSummary").innerHTML =
    `فترة التطوير: <span class="mono">${bt.splits.dev}</span> &nbsp;|&nbsp; التحقق المتدحرج: <span class="mono">${bt.splits.wf_oos}</span> &nbsp;|&nbsp; الاختبار النهائي المستقل: <span class="mono">${bt.splits.holdout_oos}</span>`;

  const mt = bt.multiple_testing_summary;
  const cumTrials = mt.cumulative_trials_all_time || mt.total_parameter_trials;
  const bonfStr = mt.bonferroni_alpha != null ? mt.bonferroni_alpha.toFixed(5) : "—";
  document.getElementById("btMultipleTesting").innerHTML = `
    <span class="meta-pill">عداد التجارب التراكمي: <strong class="mono">${cumTrials}</strong> (الحالية ${mt.total_parameter_trials})</span>
    <span class="meta-pill">عتبة Bonferroni: <strong class="mono">p &lt; ${bonfStr}</strong></span>
    <span class="meta-pill">شرط اليقين: <strong class="mono">DSR ≥ ${mt.dsr_certified_threshold || 0.95}</strong> &amp; <strong class="mono">q &lt; 0.05</strong></span>
  `;

  const tbody = document.getElementById("btStrategyBody");
  const strats = Object.values(bt.strategies || {});
  tbody.innerHTML = strats
    .map((s) => {
      const c = s.combined_oos_metrics;
      const h = s.holdout_oos_metrics;
      const mktLbl = s.market === "crypto_spot" ? "كريبتو Spot" : "أسهم أمريكية";
      const cs15 = s.cost_stress["1.5x"].expectancy_r;
      const ddiag = s.dsr_diagnostics || {};
      const srAnn = ddiag.sr_annualized != null ? ddiag.sr_annualized.toFixed(2) : "—";
      const luckAnn = ddiag.luck_bar_annualized != null ? ddiag.luck_bar_annualized.toFixed(2) : "—";
      const tierLabel = s.statistical_tier || s.classification;
      const dsrTone = s.deflated_sharpe_prob >= 0.95 ? "tone-green" : s.deflated_sharpe_prob >= 0.6 ? "tone-amber" : "tone-red";
      return `
        <tr>
          <td><strong>${s.name_ar}</strong><div class="mono" style="font-size:11px; color:var(--ink-muted);">${s.strategy_id}</div></td>
          <td>${mktLbl} / ${s.timeframe}</td>
          <td>${classBadge(tierLabel)}</td>
          <td class="mono">${c.trades_count} (${h.trades_count})</td>
          <td class="mono">${c.win_rate}%</td>
          <td class="mono">${c.payoff_ratio.toFixed(2)}</td>
          <td>${toneSigned(c.expectancy_r.toFixed(3), "R")}</td>
          <td class="mono">${c.profit_factor.toFixed(2)}</td>
          <td class="mono">${c.max_drawdown.toFixed(1)}%</td>
          <td>${toneSigned(c.total_return.toFixed(1), "%")}</td>
          <td>${toneSigned(cs15.toFixed(3), "R")}</td>
          <td class="mono">${srAnn} / ${luckAnn}</td>
          <td class="mono"><span class="${dsrTone}"><strong>${s.deflated_sharpe_prob.toFixed(2)}</strong></span> / ${s.bh_fdr_q_value.toFixed(3)}</td>
        </tr>
      `;
    })
    .join("");

  // Baselines
  const bBody = document.getElementById("btBaselinesBody");
  const bRows = [];
  Object.entries(bt.baselines || {}).forEach(([mkt, bd]) => {
    const ml = mkt === "crypto_spot" ? "كريبتو Spot" : "أسهم أمريكية";
    const bhWf = bd.wf_oos.buy_and_hold;
    const bhHo = bd.holdout_oos.buy_and_hold;
    bRows.push(`
      <tr>
        <td>${ml}</td>
        <td>Buy & Hold <span class="mono">${bd.benchmark_symbol}</span></td>
        <td>${toneSigned(bhWf.total_return, "%")}</td>
        <td class="mono">${bhWf.max_drawdown}%</td>
        <td>${toneSigned(bhHo.total_return, "%")}</td>
        <td class="mono">${bhHo.max_drawdown}%</td>
      </tr>
    `);
    const maKey = Object.keys(bd.wf_oos).find((k) => k !== "buy_and_hold");
    if (maKey) {
      const mWf = bd.wf_oos[maKey];
      const mHo = bd.holdout_oos[maKey];
      bRows.push(`
        <tr>
          <td>${ml}</td>
          <td>فلتر ${maKey} (<span class="mono">${bd.benchmark_symbol}</span>)</td>
          <td>${toneSigned(mWf.total_return, "%")}</td>
          <td class="mono">${mWf.max_drawdown}%</td>
          <td>${toneSigned(mHo.total_return, "%")}</td>
          <td class="mono">${mHo.max_drawdown}%</td>
        </tr>
      `);
    }
  });
  bBody.innerHTML = bRows.join("");

  // Portfolio
  const port = bt.portfolio || {};
  document.getElementById("portSelectionNote").textContent = port.selection_note || "";
  const pBox = document.getElementById("portfolioSummary");
  const cWrap = document.getElementById("portfolioChartWrap");
  if (port.combined_oos) {
    const pc = port.combined_oos;
    const ph = port.holdout_oos;
    pBox.innerHTML = `
      <div class="stat-tile"><span class="lbl">إجمالي صفقات المحفظة OOS</span><span class="val mono">${pc.trades_count}</span></div>
      <div class="stat-tile"><span class="lbl">التوقع (R) / PF</span><span class="val mono">${pc.expectancy_r >= 0 ? "+" : ""}${pc.expectancy_r.toFixed(3)}R / ${pc.profit_factor.toFixed(2)}</span></div>
      <div class="stat-tile"><span class="lbl">العائد OOS / أقصى انخفاض</span><span class="val mono">${pc.total_return >= 0 ? "+" : ""}${pc.total_return}% / ${pc.max_drawdown}%</span></div>
      <div class="stat-tile"><span class="lbl">العائد في Holdout (25–26)</span><span class="val">${toneSigned(ph.total_return, "%")}</span></div>
      <div class="stat-tile"><span class="lbl">التوقع في Holdout</span><span class="val">${toneSigned(ph.expectancy_r.toFixed(3), "R")}</span></div>
      <div class="stat-tile"><span class="lbl">إشارات مرفوضة بقيود المخاطرة</span><span class="val mono">${port.candidate_signals_total - port.executed_trades_total}</span></div>
    `;
    cWrap.innerHTML = renderEquitySvg(port.equity_curve || []);
  } else {
    pBox.innerHTML = `<div class="empty-cell">لم تتأهل أي استراتيجية للمحفظة المجمعة.</div>`;
    cWrap.innerHTML = "";
  }

  // Per-strategy IS vs WF vs Holdout cards
  const bGrid = document.getElementById("btPeriodBreakdowns");
  bGrid.innerHTML = strats
    .map((s) => {
      const d = s.dev_metrics;
      const w = s.wf_oos_metrics;
      const h = s.holdout_oos_metrics;
      const etfLine = s.etf_subset_oos
        ? `<div class="small-meta">فحص تحيز البقاء (ETFs فقط OOS): ${s.etf_subset_oos.trades_count} صفقة | التوقع ${s.etf_subset_oos.expectancy_r >= 0 ? "+" : ""}${s.etf_subset_oos.expectancy_r.toFixed(3)}R | PF=${s.etf_subset_oos.profit_factor.toFixed(2)}</div>`
        : "";
      const swObj = s.split_window;
      const sw = swObj
        ? `<div class="small-meta">نطاق الاختبار: IS <span class="mono">${swObj.dev}</span> | WF <span class="mono">${swObj.wf_oos}</span> | Holdout <span class="mono">${swObj.holdout_oos}</span> (تكلفة <span class="mono">${swObj.side_cost_bps * 2} bps</span> RT)</div>`
        : "";
      return `
        <div class="strat-breakdown">
          <h4><span>${s.name_ar} <span class="mono" style="font-size:11px; color:var(--ink-muted);">(${s.timeframe})</span></span> ${classBadge(s.classification)}</h4>
          ${sw}
          <div class="small-meta">المعلمات المقفلة قبل Holdout: <span class="mono">${JSON.stringify(s.locked_params)}</span> | ثبات الجيران: <strong class="mono">${s.neighbor_positive_ratio}%</strong></div>
          <div class="small-meta">${s.classification_reasons.join(" — ")}</div>
          ${etfLine}
          <table class="mini-table">
            <thead>
              <tr><th>الفترة</th><th>صفقات</th><th>نجاح</th><th>التوقع (R)</th><th>PF</th><th>انخفاض</th><th>العائد</th></tr>
            </thead>
            <tbody>
              <tr><td>التطوير IS</td><td class="mono">${d.trades_count}</td><td class="mono">${d.win_rate}%</td><td>${toneSigned(d.expectancy_r.toFixed(3), "R")}</td><td class="mono">${d.profit_factor.toFixed(2)}</td><td class="mono">${d.max_drawdown}%</td><td>${toneSigned(d.total_return, "%")}</td></tr>
              <tr><td>Walk-Forward</td><td class="mono">${w.trades_count}</td><td class="mono">${w.win_rate}%</td><td>${toneSigned(w.expectancy_r.toFixed(3), "R")}</td><td class="mono">${w.profit_factor.toFixed(2)}</td><td class="mono">${w.max_drawdown}%</td><td>${toneSigned(w.total_return, "%")}</td></tr>
              <tr><td>Holdout مستقل</td><td class="mono">${h.trades_count}</td><td class="mono">${h.win_rate}%</td><td>${toneSigned(h.expectancy_r.toFixed(3), "R")}</td><td class="mono">${h.profit_factor.toFixed(2)}</td><td class="mono">${h.max_drawdown}%</td><td>${toneSigned(h.total_return, "%")}</td></tr>
            </tbody>
          </table>
        </div>
      `;
    })
    .join("");
}

function renderEquitySvg(points) {
  if (!points || points.length < 2) return "";
  const W = 540;
  const H = 150;
  const pad = 18;
  const vals = points.map((p) => p.equity);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(maxV - minV, 1);

  const coords = points
    .map((p, i) => {
      const x = pad + (i / (points.length - 1)) * (W - 2 * pad);
      const y = H - pad - ((p.equity - minV) / span) * (H - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="display:block; background:var(--surface-subtle); border:1px solid var(--border); border-radius:8px;">
      <polyline fill="none" stroke="#0e7a5f" stroke-width="2" points="${coords}" />
      <text x="${pad}" y="14" font-size="11" fill="#4e5662" font-family="IBM Plex Mono">OOS Equity: $${Math.round(vals[0]).toLocaleString()} → $${Math.round(vals[vals.length - 1]).toLocaleString()}</text>
    </svg>
  `;
}

/* ==================== PAPER TRADING TAB ==================== */
function renderPaper() {
  const p = state.paper;
  if (!p) return;

  const hBody = document.getElementById("paperHealthBody");
  hBody.innerHTML = (p.strategy_health || [])
    .map((h) => {
      const stBadge =
        h.status === "ACTIVE"
          ? `<span class="badge badge-ok">نشطة</span>`
          : `<span class="badge badge-halted">متوقفة تلقائيًا</span>`;
      return `
        <tr>
          <td class="mono">${h.strategy_id}</td>
          <td>${stBadge}</td>
          <td class="mono">${h.closed_paper_trades}</td>
          <td class="mono">${h.paper_expectancy_r != null ? `${h.paper_expectancy_r >= 0 ? "+" : ""}${h.paper_expectancy_r}R` : "—"}</td>
          <td>${toneSigned(h.oos_benchmark.expectancy_r.toFixed(3), "R")}</td>
          <td class="mono">${h.paper_max_dd_pct}%</td>
          <td class="mono">${h.dd_halt_limit_pct}%</td>
          <td>${h.reason_ar || "ضمن الحدود المسبقة"}</td>
        </tr>
      `;
    })
    .join("");

  const tBody = document.getElementById("paperTradesBody");
  const trades = p.paper_trades || [];
  if (trades.length === 0) {
    tBody.innerHTML = `<tr><td colspan="6" class="empty-cell">لا توجد صفقات تجريبية مسجلة بعد — تُسجل تلقائيًا عند ظهور حالة (تحقق الشرط).</td></tr>`;
  } else {
    tBody.innerHTML = trades
      .map((t) => {
        const rVal = t.state === "CLOSED" ? t.r_multiple : t.last_marked_r;
        return `
          <tr>
            <td class="mono"><strong>${t.symbol}</strong></td>
            <td class="mono">${t.strategy_id}</td>
            <td><span class="badge badge-watch">${t.state}</span></td>
            <td class="mono">${t.entry_price != null ? fmtPrice(t.entry_price) : "بانتظار الافتتاح"}</td>
            <td class="mono">${fmtPrice(t.stop_level)}</td>
            <td>${rVal != null ? toneSigned(Number(rVal).toFixed(2), "R") : "—"}</td>
          </tr>
        `;
      })
      .join("");
  }

  const sBody = document.getElementById("paperSignalsBody");
  const sigs = p.signals_log || [];
  if (sigs.length === 0) {
    sBody.innerHTML = `<tr><td colspan="5" class="empty-cell">سجل الإشارات فارغ حاليًا (يُضاف تلقائيًا دون تعديل بأثر رجعي).</td></tr>`;
  } else {
    sBody.innerHTML = sigs
      .map(
        (s) => `
        <tr>
          <td class="mono">${fmtUtc(s.issued_at_utc)}</td>
          <td class="mono"><strong>${s.symbol}</strong></td>
          <td class="mono">${s.strategy_id}</td>
          <td class="mono">${fmtPrice(s.closed_price)}</td>
          <td class="mono">${fmtPrice(s.invalidation_level)}</td>
        </tr>`
      )
      .join("");
  }
}

/* ==================== DATA AUDIT TAB ==================== */
function renderAudit() {
  const a = state.audit;
  if (!a) return;
  const meta = a.metadata || {};
  const sum = meta.summary || {};

  document.getElementById("auditSummaryBox").innerHTML = `
    <p><strong>آخر تحديث:</strong> <span class="mono">${fmtUtc(meta.updated_at_utc)}</span></p>
    <p><strong>مصدر الكريبتو:</strong> ${meta.sources?.crypto_spot || "—"}</p>
    <p><strong>مصدر الأسهم الأمريكية:</strong> ${meta.sources?.us_equities || "—"}</p>
    <div class="kv-grid" style="margin-top:10px;">
      <div class="kv-item"><span class="k">إجمالي السلاسل المفحوصة</span><span class="v mono">${sum.total_series || 0}</span></div>
      <div class="kv-item"><span class="k">سليمة (OK)</span><span class="v mono tone-green">${sum.ok || 0}</span></div>
      <div class="kv-item"><span class="k">تحذيرات</span><span class="v mono tone-amber">${sum.warning || 0}</span></div>
      <div class="kv-item"><span class="k">فشل</span><span class="v mono tone-red">${sum.failed || 0}</span></div>
    </div>
  `;

  const p = a.config_portfolio || {};
  const c = a.config_costs || {};
  document.getElementById("assumptionsBox").innerHTML = `
    <ul>
      <li><strong>رأس المال التجريبي الافتراضي:</strong> <span class="mono">$${Number(p.initial_capital_usd || 0).toLocaleString()}</span> — مخاطرة <span class="mono">${((p.risk_per_trade_pct || 0) * 100).toFixed(2)}%</span> لكل صفقة (1R).</li>
      <li><strong>الحدود:</strong> حد أقصى <span class="mono">${p.max_open_positions}</span> مراكز مفتوحة، سقف مخاطرة كلية <span class="mono">${((p.max_portfolio_heat_pct || 0) * 100).toFixed(2)}%</span>، وسقف <span class="mono">${p.max_correlated_positions}</span> مراكز مترابطة (ارتباط ≥ <span class="mono">${p.correlation_warning_threshold}</span>).</li>
      <li><strong>تكاليف الكريبتو (ذهابًا وإيابًا):</strong> <span class="mono">${(c.crypto_spot.fee_bps + c.crypto_spot.half_spread_bps + c.crypto_spot.slippage_bps) * 2} bps</span> | <strong>الأسهم الأمريكية:</strong> <span class="mono">${(c.us_equities.fee_bps + c.us_equities.half_spread_bps + c.us_equities.slippage_bps) * 2} bps</span>.</li>
      <li><strong>تعارض الوقف والهدف داخل الشمعة:</strong> افتراض محافظ معلن بضرب وقف الخسارة أولًا، مع تنفيذ واقعي عند افتتاح الشمعة التالية.</li>
      <li><strong>تحيز البقاء (Survivorship Bias):</strong> موثق كقيد متبقٍ في الأسهم الفردية (Yahoo Finance)، ومخفف بإدراج 14 صندوق ETF وأسهم متعثرة وتقارير حساسية ETFs فقط.</li>
    </ul>
  `;

  const tbody = document.getElementById("auditSeriesBody");
  const audits = Object.values(meta.audit || {});
  tbody.innerHTML = audits
    .map((x) => {
      const mkt = x.market === "crypto_spot" ? "كريبتو Spot" : "أسهم أمريكية";
      const st = x.status === "OK" ? `<span class="badge badge-ok">سليم</span>` : `<span class="badge badge-near">${x.status}</span>`;
      return `
        <tr>
          <td class="mono"><strong>${x.symbol}</strong></td>
          <td>${mkt} / ${x.timeframe.toUpperCase()}</td>
          <td>${st}</td>
          <td class="mono">${x.bars}</td>
          <td class="mono">${(x.start_utc || "").slice(0, 10)} → ${(x.end_utc || "").slice(0, 10)}</td>
          <td class="mono">${x.gaps} / ${x.duplicates}</td>
          <td class="mono">${x.ohlc_errors}</td>
          <td class="mono">${x.dividends_count} / ${x.splits_count}</td>
          <td class="mono">${fmtUsd(x.median_dollar_vol_20d)}</td>
        </tr>
      `;
    })
    .join("");
}

/* ==================== BOOTSTRAP & EVENTS ==================== */
async function loadAll(fetchLive = true) {
  try {
    const [radar, backtests, paper, audit] = await Promise.all([
      fetchEndpoint(`/api/radar?live=${fetchLive ? "true" : "false"}`, "./data/radar.json"),
      fetchEndpoint("/api/backtests", "./data/backtests.json"),
      fetchEndpoint("/api/paper", "./data/paper.json"),
      fetchEndpoint("/api/data-audit", "./data/audit.json"),
    ]);
    state.radar = radar;
    state.backtests = backtests;
    state.paper = paper;
    state.audit = audit;
    if (isStaticSite) {
      const btnData = document.getElementById("btnRefreshData");
      const btnSync = document.getElementById("btnSyncPaper");
      const btnActions = document.getElementById("btnActionsRun");
      if (btnData) btnData.classList.add("hidden");
      if (btnSync) btnSync.classList.add("hidden");
      if (btnActions) btnActions.classList.remove("hidden");
      if (fetchLive) {
        await refreshLiveCryptoInBrowser(state.radar);
      }
    }
    renderRadar();
    renderBacktests();
    renderPaper();
    renderAudit();
  } catch (err) {
    document.getElementById("radarBody").innerHTML =
      `<tr><td colspan="8" class="empty-cell">تعذر تحميل البيانات: ${err.message}</td></tr>`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  // Navigation tabs
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Filters
  document.getElementById("filterMarket").addEventListener("change", renderRadar);
  document.getElementById("filterStatus").addEventListener("change", renderRadar);
  document.getElementById("filterSearch").addEventListener("input", renderRadar);
  document.getElementById("filterTimeframe").addEventListener("change", renderRadar);

  // Drawer close
  document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
  document.getElementById("drawerBackdrop").addEventListener("click", closeDrawer);

  // Action buttons
  document.getElementById("btnRefreshRadar").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = "جاري التحديث...";
    try {
      state.radar = await fetchEndpoint("/api/radar?live=true", "./data/radar.json");
      state.paper = await fetchEndpoint("/api/paper", "./data/paper.json");
      if (isStaticSite) {
        const liveCnt = await refreshLiveCryptoInBrowser(state.radar);
        const nowStr = fmtUtc(new Date().toISOString());
        showRefreshFeedback(
          `تم الفحص اللحظي (${nowStr}) وتحديث أسعار ${liveCnt} عملة رقمية مباشرة من Binance. إشارات الشموع المغلقة تتحدث تلقائيًا مرتين يوميًا (11:25م و02:10ص بتوقيت القاهرة)، أو يدويًا عبر زر (تحديث الشموع Actions ↗).`
        );
      } else {
        showRefreshFeedback(`تم تحديث الرادار والأسعار اللحظية (${fmtUtc(new Date().toISOString())}).`);
      }
      renderRadar();
      renderPaper();
    } catch (err) {
      showRefreshFeedback(`تعذر التحديث: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "تحديث الرادار";
    }
  });

  document.getElementById("btnRefreshData").addEventListener("click", async (e) => {
    e.target.disabled = true;
    e.target.textContent = "جاري التحديث...";
    try {
      await fetchJson("/api/refresh-data", { method: "POST" });
      await loadAll(true);
    } finally {
      e.target.disabled = false;
      e.target.textContent = "جلب أحدث الشموع";
    }
  });

  document.getElementById("btnSyncPaper").addEventListener("click", async (e) => {
    e.target.disabled = true;
    try {
      const res = await fetchJson("/api/paper/sync", { method: "POST" });
      state.paper = res.state;
      renderPaper();
    } finally {
      e.target.disabled = false;
    }
  });

  loadAll(true);
});
